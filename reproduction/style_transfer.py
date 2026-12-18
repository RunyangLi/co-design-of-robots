#!/usr/bin/env python3
"""Morphology style transfer guided by a fitted critic.

A good body of LOKI cluster A is changed step by step with DERL's own mutations
toward the style of cluster B, meaning toward B's centre in the VAE latent space
that LOKI clusters, while the critic fitted for a frozen policy keeps the
predicted return high. Nothing here decodes latents: every candidate is a real
DERL body, and the VAE only measures how far its code is from B's centre.

Score of a candidate (higher is better):
    (critic mean - PESSIMISM * critic spread - target mean) / target sd
    - LAMBDA * distance(code, centre of B) / distance(code of the source, centre of B)

Subcommands
    pick     no rollouts. Encodes the test bodies (a check that the encoding
             reproduces the clustering), chooses the source body and the target
             clusters, and lists the best existing bodies of each target cluster.
             Writes pairs.json and encoding_check.json.
    search   no rollouts of the policy. One pair, every lambda; for each lambda a
             (population + children) evolution scored by critic and VAE.
             Writes pair_<i>/lam_<x>/{candidates.jsonl,final.json,bodies/}.
    verify   gathers the bodies to check (sources, bodies found, the best existing
             bodies of each target cluster) into one walker folder and a
             selection.json for critic_eval.py rollout.
    report   joins the rollout rows with the search records; writes report.json
             and REPORT.md.

Example (repository root, loki environment)
    O=metamorph/output; P=$O/critic_plan; S=$O/style_transfer
    python reproduction/style_transfer.py pick --reference $O/critic40 --plan $P \
        --vae <vae checkpoint> --out $S
    python reproduction/style_transfer.py search --out $S --pair 0
    python reproduction/style_transfer.py verify --out $S
    python reproduction/critic_eval.py rollout --snapshot ... --config ... \
        --selection $S/verify/selection.json --walker-dir $S/verify/eval_walkers \
        --out $S/verify/rows.jsonl --replicates 4
    python reproduction/style_transfer.py report --out $S
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "style_transfer_v1"


# ----------------------------------------------------------------------------- helpers

def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(str(temporary), str(path))


def load_rows(path):
    with open(str(path)) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def body_returns(rows, metric="window_reward_sum"):
    values = defaultdict(list)
    for row in rows:
        if row.get(metric) is not None:
            values[row["name"]].append(float(row[metric]))
    return {name: (float(np.mean(v)), len(v)) for name, v in values.items()}


def digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


def add_paths():
    for location in (ROOT / "derl", ROOT / "metamorph", ROOT):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))


def policy_files(plan, policy):
    folder = Path(plan) / "policies" / policy
    snapshot = Path((folder / "snapshot").read_text().strip())
    config = Path((folder / "config").read_text().strip())
    critic = folder / "fit" / "critic.pt"
    for required in (snapshot, config, critic):
        if not required.is_file():
            raise SystemExit("Missing input: {}".format(required))
    return snapshot, config, critic


# ----------------------------------------------------------------------------- VAE codes

class Encoder(object):
    """VAE posterior mean of a body, from its DERL state (the same vector LOKI clusters)."""

    def __init__(self, checkpoint, device):
        add_paths()
        import torch
        from tools.util import (D_TOKEN, N_TOKENS, CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN,
                                THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS)
        from tools.pkl_2_vec_new import pkl_to_vec
        from vae.model import Model_VAE
        self.torch, self.pkl_to_vec = torch, pkl_to_vec
        self.split = [CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN, 1]
        self.classes = [THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS]
        self.d_token = D_TOKEN
        self.device = torch.device(device)
        model = Model_VAE(4, N_TOKENS, D_TOKEN, 32, 32, n_head=4, factor=8)  # as cluster_epoch191.py
        model.load_state_dict(torch.load(str(checkpoint), map_location="cpu", weights_only=True))
        self.model = model.to(self.device).eval()

    def vector(self, pkl_bytes):
        """(11, D_TOKEN) tensor, or None when the body is outside the VAE's range (3 to 11 tokens)."""
        try:
            vec, mask = self.pkl_to_vec(pickle.loads(pkl_bytes))
        except (ValueError, KeyError, IndexError):
            return None
        # Absent fields are -1 in the vector; the clustering run zeroes them through the mask.
        return vec.float().masked_fill(mask == 0, 0)

    def codes(self, vectors):
        """Posterior means, flattened, for a list of (11, D_TOKEN) tensors."""
        torch = self.torch
        from torch.nn.functional import one_hot
        if not vectors:
            return np.zeros((0, 11 * 32), dtype=np.float32)
        x = torch.stack(vectors).to(self.device)
        x_con, x_cat, x_binary, x_depth = x.split(self.split, dim=-1)
        categorical = torch.cat([one_hot(x_cat[:, :, i].long(), num_classes=self.classes[i])
                                 for i in range(len(self.classes))], dim=-1)
        x_num = torch.cat([x_con, categorical.float(), x_binary], dim=-1)
        with torch.no_grad():
            _, _, _, mu_z, _ = self.model(x_num, x_depth)
        return mu_z.reshape(len(vectors), -1).cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------------------- critic and bodies

class Scorer(object):
    """Builds each candidate in the evaluation environment, reads its first observation
    and returns the fitted critic's prediction (mean and spread over the ensemble)."""

    def __init__(self, snapshot, config, critic, work, device, batch_envs, placeholder):
        add_paths()
        os.chdir(str(ROOT / "metamorph"))  # config asset paths are relative to it
        import torch
        from metamorph.config import cfg
        cfg.merge_from_file(str(config))
        if not cfg.LOKI.FINETUNE:
            raise SystemExit("The policy was not trained with LOKI.FINETUNE True")
        cfg.CRITIC.ATTRIBUTE_JITTER = 0.0
        self.walkers = Path(work) / "walkers"
        # Same layout as critic_bodies.py's eval_walkers: the environment reads the body from
        # tmp_samples/xml (a link to xml), its DERL state from unimal_init, and loads the two
        # walkers named in cfg.ENV.WALKERS from xml when it is built.
        for sub in ("xml", "unimal_init"):
            (self.walkers / sub).mkdir(parents=True, exist_ok=True)
        link = self.walkers / "tmp_samples" / "xml"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            os.symlink("../xml", str(link))
        for name in ("placeholder0", "placeholder1"):
            (self.walkers / "xml" / (name + ".xml")).write_bytes(placeholder["xml"])
            (self.walkers / "unimal_init" / (name + ".pkl")).write_bytes(placeholder["pkl"])
        cfg.OUT_DIR = str(work)
        cfg.ENV.WALKER_DIR = str(self.walkers)
        cfg.ENV.WALKERS = ["placeholder0", "placeholder1"]  # with fewer, make_vec_envs ignores tmp_sample
        cfg.VECENV.TYPE = "DummyVecEnv"  # in process; candidates only need a reset
        cfg.DEVICE = device
        from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms  # metamorph before derl
        from derl.config import cfg as derl_cfg
        from derl.envs.morphology import SymmetricUnimal
        import gym
        entry_point = str(gym.envs.registry.spec("Unimal-eval-v0").entry_point)
        if "metamorph" not in entry_point:
            raise SystemExit("Unimal-eval-v0 is not metamorph's environment: " + entry_point)
        derl_cfg.OUT_DIR = str(self.walkers / "tmp_samples")
        self.torch, self.cfg = torch, cfg
        self.make_vec_envs, self.set_ob_rms = make_vec_envs, set_ob_rms
        self.SymmetricUnimal, self.mutation_ops = SymmetricUnimal, list(derl_cfg.EVO.MUTATION_OPS)
        self.max_limbs = derl_cfg.LIMB.MAX_LIMBS
        self.device = torch.device(device)
        actor_critic, self.ob_rms = torch.load(str(snapshot), map_location="cpu", weights_only=False)
        self.seq_len = actor_critic.seq_len
        saved = torch.load(str(critic), map_location="cpu", weights_only=False)
        self.target_mean, self.target_sd = float(saved["target_mean"]), float(saved["target_sd"])
        self.members = []
        for state in saved["members"]:
            net = copy.deepcopy(actor_critic.v_net)
            net.load_state_dict(state)
            self.members.append(net.to(self.device).eval())
        self.batch_envs = batch_envs
        self.scratch = Path(tempfile.mkdtemp(prefix="style_", dir=str(work)))

    # bodies ------------------------------------------------------------------

    def mutate(self, parent, child_id, rng, n_ops):
        """A child of parent (dict with pkl and xml bytes) after n_ops DERL mutations, or None."""
        state = random.getstate(), np.random.get_state()
        random.seed(int(rng.randint(2 ** 31))), np.random.seed(int(rng.randint(2 ** 31)))
        try:
            unimal = self.SymmetricUnimal(id_=child_id, init_pkl=parent["pkl"], init_xml=parent["xml"])
            ops = []
            for _ in range(n_ops):
                op = unimal.choose_mutation()
                while unimal.num_limbs >= self.max_limbs and op == "grow_limb":
                    op = unimal.choose_mutation()
                unimal.mutate(op)
                ops.append(op)
            xml_dir, pkl_dir = self.scratch / "xml", self.scratch / "pkl"
            xml_dir.mkdir(exist_ok=True), pkl_dir.mkdir(exist_ok=True)
            unimal.save_random(str(xml_dir), str(pkl_dir))
            xml = (xml_dir / (child_id + ".xml")).read_bytes()
            pkl = (pkl_dir / (child_id + ".pkl")).read_bytes()
            (xml_dir / (child_id + ".xml")).unlink(), (pkl_dir / (child_id + ".pkl")).unlink()
            return {"xml": xml, "pkl": pkl, "ops": ops}
        except Exception as error:  # an invalid mutation just yields no child
            return {"error": "{}: {}".format(type(error).__name__, error)}
        finally:
            random.setstate(state[0]), np.random.set_state(state[1])

    # critic ------------------------------------------------------------------

    def _values(self, prop, mask):
        torch = self.torch
        tokens = prop.reshape(prop.shape[0], self.seq_len, -1).permute(1, 0, 2)
        out = []
        with torch.no_grad():
            for net in self.members:
                limbs, _ = net(tokens, mask, {}, None)
                limbs = limbs * (~mask)
                out.append((limbs.sum(dim=1) / (self.seq_len - mask.sum(dim=1))).reshape(-1).cpu().numpy())
        return np.array(out)  # members x bodies, standardised units

    def _first_observations(self, ids):
        ids = list(ids)
        env = self.make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                 sampled_ids=ids, seed=0)
        try:
            self.set_ob_rms(env, self.ob_rms)
            obs = env.reset()
            prop = obs["proprioceptive"].detach().cpu().numpy().astype(np.float32)
            mask = obs["obs_padding_mask"].detach().cpu().numpy().astype(bool)
        finally:
            env.close()
        return prop, mask

    def predict(self, bodies):
        """bodies: list of dicts with name, pkl, xml. Returns {name: (mean, spread)} in return
        units for the bodies that build; failures map to None."""
        files = lambda body: (self.walkers / "xml" / (body["name"] + ".xml"),
                              self.walkers / "unimal_init" / (body["name"] + ".pkl"))
        for body in bodies:
            xml_path, pkl_path = files(body)
            xml_path.write_bytes(body["xml"])
            pkl_path.write_bytes(body["pkl"])
        result = {}

        def run(chunk):
            prop, mask = self._first_observations([b["name"] for b in chunk])
            ok = np.isfinite(prop).all(axis=1)
            values = self._values(self.torch.from_numpy(prop).to(self.device),
                                  self.torch.from_numpy(mask).to(self.device))
            for index, body in enumerate(chunk):
                if not ok[index]:
                    result[body["name"]] = None
                    continue
                column = values[:, index]
                result[body["name"]] = (float(column.mean() * self.target_sd + self.target_mean),
                                        float(column.std() * self.target_sd))

        for start in range(0, len(bodies), self.batch_envs):
            chunk = bodies[start:start + self.batch_envs]
            try:
                run(chunk)
            except Exception:  # find the body that does not build
                for body in chunk:
                    try:
                        run([body])
                    except Exception:
                        result[body["name"]] = None
        for body in bodies:
            for path in files(body):
                if path.exists():
                    path.unlink()
        return result


# ----------------------------------------------------------------------------- pick

def read_body(walker_dir, name):
    walker_dir = Path(walker_dir)
    return {"name": name, "xml": (walker_dir / "xml" / (name + ".xml")).read_bytes(),
            "pkl": (walker_dir / "unimal_init" / (name + ".pkl")).read_bytes()}


def pick(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference, plan = args.reference.resolve(), args.plan.resolve()
    policy = args.policy or (plan / "best_policy").read_text().strip()
    snapshot, config, critic = policy_files(plan, policy)
    clustering = reference / "clustering"
    centers = np.load(str(clustering / "centers.npy")).reshape(-1, 11 * 32)
    latents = np.load(str(clustering / "latents.npy"), mmap_mode="r")
    keys = {key: index for index, key in enumerate(read_json(clustering / "keys.json"))}

    test_selection = read_json(reference / "labels" / "selection.json")
    test_walkers = reference / "labels" / "eval_walkers"
    test_returns = body_returns(load_rows(plan / "policies" / policy / "test.jsonl"))
    label_selection = read_json(plan / "bodies" / "selection.json")
    label_walkers = plan / "bodies" / "eval_walkers"
    label_rows = plan / "policies" / policy / "train.jsonl"
    label_returns = body_returns(load_rows(label_rows)) if label_rows.exists() else {}

    encoder = Encoder(args.vae, args.device)
    existing = []  # every body with a simulated return under this policy
    for selection, walkers, returns, kind in ((test_selection, test_walkers, test_returns, "test"),
                                              (label_selection, label_walkers, label_returns, "label")):
        for body in selection["bodies"]:
            if body["name"] in returns and (walkers / "xml" / (body["name"] + ".xml")).exists():
                existing.append(dict(body, kind=kind, walkers=str(walkers),
                                     ret=returns[body["name"]][0], reps=returns[body["name"]][1]))
    vectors, usable = [], []
    for body in existing:
        vector = encoder.vector((Path(body["walkers"]) / "unimal_init" / (body["name"] + ".pkl")).read_bytes())
        if vector is not None:
            vectors.append(vector)
            usable.append(body)
    codes = np.concatenate([encoder.codes(vectors[i:i + 512]) for i in range(0, len(vectors), 512)])
    to_centres = np.linalg.norm(codes[:, None, :] - centers[None, :, :], axis=2)
    nearest = to_centres.argmin(axis=1)

    # Encoding check: the posterior mean of a body should sit by its stored latent and centre.
    labels = np.array([b["cluster"] for b in usable])
    stored = np.array([np.asarray(latents[keys[b["key"]]]).reshape(-1) if b.get("key") in keys
                       else np.full(11 * 32, np.nan) for b in usable])
    to_stored = np.linalg.norm(codes - stored, axis=1)
    own = to_centres[np.arange(len(usable)), labels]
    other = np.where(np.eye(len(centers), dtype=bool)[labels], np.inf, to_centres).min(axis=1)
    check = {"bodies": len(usable), "nearest_centre_is_label": float(np.mean(nearest == labels)),
             "median_distance_to_stored_latent": float(np.nanmedian(to_stored)),
             "median_distance_to_own_centre": float(np.median(own)),
             "median_distance_to_nearest_other_centre": float(np.median(other))}
    write_json(out / "encoding_check.json", check)
    print("encoding check:", json.dumps(check), flush=True)

    # Source: the best tested body (two replicates); targets: near, middle and far clusters.
    tested = [i for i, b in enumerate(usable) if b["kind"] == "test"]
    if args.source:
        source_index = next(i for i in tested if usable[i]["name"] == args.source)
    else:
        source_index = max(tested, key=lambda i: usable[i]["ret"])
    source = usable[source_index]
    a = int(source["cluster"])
    centre_gap = np.linalg.norm(centers - centers[a], axis=1)
    order = [int(c) for c in np.argsort(centre_gap) if int(c) != a]
    if args.targets:
        targets = [int(t) for t in args.targets.split(",")]
    else:
        quantiles = np.linspace(0.15, 0.85, args.n_targets)
        targets = []
        for q in quantiles:
            candidate = order[min(int(round(q * (len(order) - 1))), len(order) - 1)]
            while candidate in targets:
                candidate = order[(order.index(candidate) + 1) % len(order)]
            targets.append(candidate)
    source_code = codes[source_index]
    pairs = []
    for index, b in enumerate(targets):
        members = [i for i, body in enumerate(usable) if body["cluster"] == b]
        d_source = float(np.linalg.norm(source_code - centers[b]))
        member_rel = [float(to_centres[i, b] / d_source) for i in members]
        best = sorted(members, key=lambda i: -usable[i]["ret"])[:args.existing]
        pairs.append({"index": index, "source": source["name"], "source_walkers": source["walkers"],
                      "source_return": source["ret"], "a": a, "b": b,
                      "centre_gap": float(centre_gap[b]), "source_distance_to_b": d_source,
                      "member_relative_distance_median": float(np.median(member_rel)) if member_rel else None,
                      "member_relative_distance_q90": float(np.quantile(member_rel, 0.9)) if member_rel else None,
                      "b_members_with_returns": len(members),
                      "existing_best": [{"name": usable[i]["name"], "walkers": usable[i]["walkers"],
                                         "kind": usable[i]["kind"], "return": usable[i]["ret"],
                                         "reps": usable[i]["reps"],
                                         "relative_distance": float(to_centres[i, b] / d_source)}
                                        for i in best]})
    meta = {"format": FORMAT, "policy": policy, "snapshot": str(snapshot), "config": str(config),
            "critic": str(critic), "vae": str(args.vae.resolve()), "clustering": str(clustering),
            "reference": str(reference), "plan": str(plan), "pairs": pairs, "encoding_check": check}
    write_json(out / "pairs.json", meta)
    print("source {} (cluster {}, return {:.1f}); targets {}".format(
        source["name"], a, source["ret"], ", ".join("{} (centre gap {:.1f})".format(p["b"], p["centre_gap"])
                                                   for p in pairs)), flush=True)


# ----------------------------------------------------------------------------- search

def search(args):
    out = args.out.resolve()
    meta = read_json(out / "pairs.json")
    pair = meta["pairs"][args.pair]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    work = out / "pair_{}".format(args.pair)
    work.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(Path(meta["vae"]), args.device)
    source = read_body(pair["source_walkers"], pair["source"])
    scorer = Scorer(meta["snapshot"], meta["config"], meta["critic"], work, args.device, args.batch_envs, source)
    centres = np.load(str(Path(meta["clustering"]) / "centers.npy")).reshape(-1, 11 * 32)
    b = pair["b"]
    source_code = encoder.codes([encoder.vector(source["pkl"])])[0]
    d_source = float(np.linalg.norm(source_code - centres[b]))
    mean, sd = scorer.target_mean, scorer.target_sd

    def evaluate(bodies):
        """Adds code distance, nearest cluster, critic prediction and score to each body."""
        kept = []
        for body in bodies:
            vector = encoder.vector(body["pkl"])
            if vector is None:
                body["invalid"] = "outside the VAE's token range"
                continue
            body["vector"] = vector
            kept.append(body)
        if not kept:
            return []
        codes = encoder.codes([body["vector"] for body in kept])
        predictions = scorer.predict(kept)
        scored = []
        for body, code in zip(kept, codes):
            body.pop("vector")
            prediction = predictions.get(body["name"])
            if prediction is None:
                body["invalid"] = "does not build or non-finite observation"
                continue
            gaps = np.linalg.norm(centres - code, axis=1)
            body.update(pred=prediction[0], spread=prediction[1], distance_b=float(gaps[b]),
                        relative_distance=float(gaps[b] / d_source), nearest=int(gaps.argmin()))
            scored.append(body)
        return scored

    for lam in lambdas:
        run = work / "lam_{:g}".format(lam)
        if (run / "final.json").exists() and not args.overwrite:
            print("lambda {:g}: done already".format(lam), flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        rng = np.random.RandomState(args.seed + int(1000 * lam) + 7919 * args.pair)
        started = time.time()

        def score(body):
            return ((body["pred"] - args.pessimism * body["spread"] - mean) / sd
                    - lam * body["relative_distance"])

        start = dict(source, name="p{}l{:g}g00c000".format(args.pair, lam), parent=None, ops=[],
                     n_mutations=0, generation=0)
        population = evaluate([start])
        if not population:
            raise SystemExit("The source body does not score: " + json.dumps(start.get("invalid")))
        for body in population:
            body["score"] = score(body)
        seen = {digest(population[0]["xml"])}
        archive = list(population)
        failures = defaultdict(int)
        with open(str(run / "candidates.jsonl"), "w") as stream:
            def record(body):
                stream.write(json.dumps({k: v for k, v in body.items() if k not in ("xml", "pkl")}) + "\n")
            record(population[0])
            for generation in range(1, args.generations + 1):
                children = []
                for p_index, parent in enumerate(population):
                    for c_index in range(args.children):
                        name = "p{}l{:g}g{:02d}c{:03d}".format(args.pair, lam, generation,
                                                              p_index * args.children + c_index)
                        n_ops = 2 if rng.rand() < args.two_ops else 1
                        child = scorer.mutate(parent, name, rng, n_ops)
                        if "error" in child:
                            failures["mutation"] += 1
                            continue
                        key = digest(child["xml"])
                        if key in seen:
                            failures["duplicate"] += 1
                            continue
                        seen.add(key)
                        children.append(dict(child, name=name, parent=parent["name"], generation=generation,
                                             n_mutations=parent["n_mutations"] + n_ops))
                scored = evaluate(children)
                failures["invalid"] += len(children) - len(scored)
                for body in scored:
                    body["score"] = score(body)
                    record(body)
                archive.extend(scored)
                population = sorted(population + scored, key=lambda body: -body["score"])[:args.population]
                best = population[0]
                print("pair {} lambda {:g} gen {:2d}: {} children, best score {:.2f} pred {:.1f} rel dist {:.2f} "
                      "nearest {} ({:.0f} s)".format(args.pair, lam, generation, len(scored), best["score"],
                                                     best["pred"], best["relative_distance"], best["nearest"],
                                                     time.time() - started), flush=True)
                stream.flush()
        # Keep the final population and the best bodies that ended up nearest to B.
        in_b = sorted([body for body in archive if body["nearest"] == b], key=lambda body: -body["score"])
        keep = {body["name"]: body for body in population}
        for body in in_b[:args.keep_in_b]:
            keep[body["name"]] = body
        bodies = run / "bodies"
        for sub in ("xml", "unimal_init"):
            (bodies / sub).mkdir(parents=True, exist_ok=True)
        for name, body in keep.items():
            (bodies / "xml" / (name + ".xml")).write_bytes(body["xml"])
            (bodies / "unimal_init" / (name + ".pkl")).write_bytes(body["pkl"])
        strip = lambda body: {k: v for k, v in body.items() if k not in ("xml", "pkl")}
        write_json(run / "final.json", {
            "pair": args.pair, "lambda": lam, "a": pair["a"], "b": b, "source": pair["source"],
            "source_distance_to_b": d_source, "pessimism": args.pessimism, "generations": args.generations,
            "population_size": args.population, "children": args.children, "evaluated": len(archive),
            "failures": dict(failures), "seconds": time.time() - started,
            "population": [strip(body) for body in population],
            "best_in_b": [strip(body) for body in in_b[:args.keep_in_b]]})
        print("lambda {:g}: {} candidates scored, {} nearest to cluster {}".format(
            lam, len(archive), len(in_b), b), flush=True)
    shutil.rmtree(str(scorer.scratch), ignore_errors=True)


# ----------------------------------------------------------------------------- verify

def verify(args):
    out = args.out.resolve()
    meta = read_json(out / "pairs.json")
    folder = out / "verify"
    walkers = folder / "eval_walkers"
    for sub in ("xml", "unimal_init"):
        (walkers / sub).mkdir(parents=True, exist_ok=True)
    link = walkers / "tmp_samples" / "xml"  # where make_vec_envs(tmp_sample=True) looks
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        os.symlink("../xml", str(link))
    chosen, seen = [], set()

    def add(name, source_dir, record):
        if name in seen:
            return
        seen.add(name)
        source_dir = Path(source_dir)
        shutil.copyfile(str(source_dir / "xml" / (name + ".xml")), str(walkers / "xml" / (name + ".xml")))
        shutil.copyfile(str(source_dir / "unimal_init" / (name + ".pkl")),
                        str(walkers / "unimal_init" / (name + ".pkl")))
        chosen.append(dict(record, name=name))

    for pair in meta["pairs"]:
        add(pair["source"], pair["source_walkers"], {"role": "source", "pair": pair["index"], "cluster": pair["a"]})
        for body in pair["existing_best"][:args.existing]:
            add(body["name"], body["walkers"], {"role": "existing", "pair": pair["index"], "cluster": pair["b"],
                                                "previous_return": body["return"]})
        for run in sorted((out / "pair_{}".format(pair["index"])).glob("lam_*")):
            final_path = run / "final.json"
            if not final_path.exists():
                continue
            final = read_json(final_path)
            picks = final["population"][:args.top]
            picks += [b for b in final["best_in_b"] if b["name"] not in {p["name"] for p in picks}][:args.top_in_b]
            for body in picks:
                add(body["name"], run / "bodies", {"role": "found", "pair": pair["index"], "cluster": body["nearest"],
                                                   "lambda": final["lambda"], "pred": body["pred"],
                                                   "spread": body["spread"],
                                                   "relative_distance": body["relative_distance"],
                                                   "nearest": body["nearest"], "n_mutations": body["n_mutations"],
                                                   "score": body["score"]})
    write_json(folder / "selection.json", {"format": FORMAT, "bodies": chosen})
    counts = defaultdict(int)
    for body in chosen:
        counts[body["role"]] += 1
    print("{} bodies to roll out: {}".format(len(chosen), dict(counts)), flush=True)


# ----------------------------------------------------------------------------- report

def report(args):
    out = args.out.resolve()
    meta = read_json(out / "pairs.json")
    selection = read_json(out / "verify" / "selection.json")["bodies"]
    rows = load_rows(out / "verify" / "rows.jsonl")
    values = defaultdict(list)
    for row in rows:
        values[row["name"]].append(float(row["window_reward_sum"]))
    sim = {name: (float(np.mean(v)), float(np.std(v)), len(v)) for name, v in values.items()}
    lines, result = ["# Style transfer check", ""], {"pairs": []}
    found_pred, found_sim = [], []
    for pair in meta["pairs"]:
        bodies = [b for b in selection if b["pair"] == pair["index"] and b["name"] in sim]
        existing = [b for b in bodies if b["role"] == "existing"]
        found = [b for b in bodies if b["role"] == "found"]
        best_existing = max((sim[b["name"]][0] for b in existing), default=None)
        entry = {"pair": pair["index"], "a": pair["a"], "b": pair["b"], "centre_gap": pair["centre_gap"],
                 "source_return": sim[pair["source"]][0] if pair["source"] in sim else None,
                 "best_existing_b_return": best_existing,
                 "typical_b_relative_distance": pair["member_relative_distance_median"], "found": []}
        lines += ["## Pair {}: cluster {} -> {} (centre gap {:.1f})".format(pair["index"], pair["a"], pair["b"],
                                                                         pair["centre_gap"]), "",
                  "- source {}: {:.1f}".format(pair["source"], entry["source_return"] or float("nan")),
                  "- best of {} existing cluster-{} bodies: {:.1f}".format(len(existing), pair["b"],
                                                                         best_existing or float("nan")),
                  "- typical relative distance of cluster-{} bodies to their centre: {:.2f}".format(
                      pair["b"], pair["member_relative_distance_median"] or float("nan")), "",
                  "| lambda | body | mutations | rel. distance | nearest | critic | simulated (sd) |",
                  "|---|---|---|---|---|---|---|"]
        for b in sorted(found, key=lambda b: (b["lambda"], -b["score"])):
            mean, spread, n = sim[b["name"]]
            entry["found"].append(dict(b, simulated=mean, simulated_sd=spread, replicates=n))
            found_pred.append(b["pred"]), found_sim.append(mean)
            lines.append("| {:g} | {} | {} | {:.2f} | {} | {:.1f} | {:.1f} ({:.1f}) |".format(
                b["lambda"], b["name"], b["n_mutations"], b["relative_distance"], b["nearest"], b["pred"], mean, spread))
        lines.append("")
        result["pairs"].append(entry)
    if len(found_pred) > 2:
        sys.path.insert(0, str(ROOT / "reproduction"))
        from critic_eval import spearman
        result["critic_vs_simulation_on_found"] = spearman(found_pred, found_sim)
        result["critic_minus_simulation_on_found"] = float(np.mean(np.array(found_pred) - np.array(found_sim)))
        corr = result["critic_vs_simulation_on_found"]
        lines += ["Critic on the bodies found: rank correlation {}, mean over-prediction {:.1f}".format(
            "n/a" if corr is None else "{:.2f}".format(corr), result["critic_minus_simulation_on_found"]), ""]
    write_json(out / "report.json", result)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pick")
    p.add_argument("--reference", required=True, type=Path, help="critic40: labels/ and clustering/")
    p.add_argument("--plan", required=True, type=Path, help="critic_plan: policies/<policy>/ and bodies/")
    p.add_argument("--policy", help="default: the plan's best_policy")
    p.add_argument("--vae", required=True, type=Path, help="VAE checkpoint the clustering was made with")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--source", help="name of a test body (default: the best tested body)")
    p.add_argument("--targets", help="comma-separated target clusters (default: near, middle, far)")
    p.add_argument("--n-targets", type=int, default=3)
    p.add_argument("--existing", type=int, default=10, help="best existing bodies listed per target")
    p.add_argument("--device", default="cpu")
    p.set_defaults(function=pick)
    s = commands.add_parser("search")
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--pair", required=True, type=int)
    s.add_argument("--lambdas", default="0,1,3,10")
    s.add_argument("--generations", type=int, default=15)
    s.add_argument("--population", type=int, default=8)
    s.add_argument("--children", type=int, default=16, help="children per parent and generation")
    s.add_argument("--two-ops", type=float, default=0.3, help="share of children with two mutations")
    s.add_argument("--pessimism", type=float, default=1.0, help="critic spread subtracted, in sd of the ensemble")
    s.add_argument("--keep-in-b", type=int, default=10)
    s.add_argument("--batch-envs", type=int, default=64)
    s.add_argument("--device", default="cpu")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(function=search)
    v = commands.add_parser("verify")
    v.add_argument("--out", required=True, type=Path)
    v.add_argument("--top", type=int, default=2, help="best of the final population per lambda")
    v.add_argument("--top-in-b", type=int, default=3, help="best bodies nearest to B per lambda")
    v.add_argument("--existing", type=int, default=5, help="best existing bodies per target cluster")
    v.set_defaults(function=verify)
    r = commands.add_parser("report")
    r.add_argument("--out", required=True, type=Path)
    r.set_defaults(function=report)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

"""CMA-ES over LOKI's VAE latent space, with the fitted critic as a cheap screen.

Each generation CMA-ES proposes latents around its mean; each latent is decoded to a body
(latent_bodies.py) and bodies that are not valid UNIMALs are dropped. What happens next
depends on --mode:

  screen  the fitted critic scores all valid candidates (prescreen x lam of them); the lam
          best by critic (mean - pessimism * ensemble spread) are simulated with the frozen
          policy, and CMA-ES ranks them by the simulated return            (arm 3; arm 4
          adds --pessimism and critic refits, not yet here)
  sim     lam candidates, all simulated; CMA-ES ranks by simulated return (arm 1)
  critic  lam candidates, ranked by critic alone; --monitor of them simulated (arm 2)

The search space is the 352-dimensional posterior-mean code, scaled per dimension by the
spread of the reference bodies' codes, centred on the start body's code. Fitness is the
200-step window reward sum under the frozen policy (the critic's label), mean over
--replicates. At the end the best distinct bodies and the start body are re-simulated with
--final-replicates.

    python reproduction/latent_search.py roundtrip --walker-dir DIR [--vae CKPT] [--random 200]
    python reproduction/latent_search.py run --reference REF --plan PLAN --vae CKPT --out OUT
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_transfer as st  # noqa: E402
from latent_bodies import (BodyError, Builder, LatentCodec, compare_bodies,  # noqa: E402
                           tokens_from_vec, tokens_to_spec)


def digest(data):
    return hashlib.sha256(data).hexdigest()[:16]


REFIT_MIN_BODIES = 20  # fewer simulated bodies than this: no refit


def st_spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return 0.0
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load_base_data(plan, policy):
    """The critic's own data: first observations of the policy folder's train and test
    rollouts, each row with its body's mean window reward sum."""
    folder = Path(plan) / "policies" / policy
    props, masks, targets = [], [], []
    for stem in ("train", "test", "train_variants", "test_variants"):
        rows_path, obs_path = folder / (stem + ".jsonl"), folder / (stem + ".npz")
        if not (rows_path.exists() and obs_path.exists()):
            continue
        data = np.load(str(obs_path))
        where = {(str(n), int(r)): i for i, (n, r) in enumerate(zip(data["names"], data["replicate"]))}
        rows = st.load_rows(rows_path)
        means = {name: value[0] for name, value in st.body_returns(rows).items()}
        index, target = [], []
        for row in rows:
            key = (row["name"], int(row["replicate"]))
            if key in where and row.get("window_reward_sum") is not None:
                index.append(where[key])
                target.append(means[row["name"]])
        props.append(data["proprioceptive"][index])
        masks.append(data["obs_padding_mask"][index])
        targets.append(np.array(target, dtype=np.float64))
    if not props:
        raise SystemExit("No train/test rollouts with observations in " + str(folder))
    return {"prop": np.concatenate(props).astype(np.float32), "mask": np.concatenate(masks).astype(bool),
            "target": np.concatenate(targets)}


def load_search_data(dirs):
    """First observations and mean returns of bodies simulated by earlier or current runs
    (each dir holds obs/gen_*.npz)."""
    names, props, masks, targets = [], [], [], []
    for folder in dirs:
        for path in sorted(Path(folder).glob("obs/gen_*.npz")):
            data = np.load(str(path))
            names += ["{}/{}".format(Path(folder).name, n) for n in data["names"]]
            props.append(data["proprioceptive"])
            masks.append(data["obs_padding_mask"])
            targets.append(data["returns"].astype(np.float64))
    if not props:
        return {"names": np.array([]), "prop": None, "mask": None, "target": np.array([])}
    return {"names": np.array(names), "prop": np.concatenate(props).astype(np.float32),
            "mask": np.concatenate(masks).astype(bool), "target": np.concatenate(targets)}


# ----------------------------------------------------------------------------- CMA-ES

class CMAES(object):
    """Standard (mu/mu_w, lambda) CMA-ES (Hansen's tutorial), maximising."""

    def __init__(self, n, sigma, lam, seed):
        self.n, self.sigma, self.lam = n, float(sigma), lam
        self.rng = np.random.RandomState(seed)
        self.mu = lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        n, mueff = float(n), self.mueff
        self.cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        self.cs = (mueff + 2) / (n + mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + mueff)
        self.cmu = min(1 - self.c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.m = np.zeros(self.n)
        self.pc, self.ps = np.zeros(self.n), np.zeros(self.n)
        self.B, self.D = np.eye(self.n), np.ones(self.n)
        self.C = np.eye(self.n)
        self.generation = 0

    def ask(self, k):
        """k samples; returns (x, y) with x = m + sigma * y."""
        z = self.rng.standard_normal((k, self.n))
        y = (z * self.D) @ self.B.T
        return self.m + self.sigma * y, y

    def tell(self, y, fitness):
        """y: (lam, n) steps of the ranked samples; fitness: higher is better (-inf allowed)."""
        order = np.argsort(-np.asarray(fitness), kind="stable")[:self.mu]
        yw = self.w @ y[order]
        self.m = self.m + self.sigma * yw
        c_inv_sqrt = (self.B / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (c_inv_sqrt @ yw)
        self.generation += 1
        norm_ps = np.linalg.norm(self.ps)
        hsig = norm_ps / np.sqrt(1 - (1 - self.cs) ** (2 * self.generation)) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (y[order].T * self.w) @ y[order]
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= np.exp((self.cs / self.damps) * (norm_ps / self.chin - 1))
        self.C = (self.C + self.C.T) / 2
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))

    def state(self):
        return {"m": self.m, "pc": self.pc, "ps": self.ps, "C": self.C, "sigma": self.sigma,
                "generation": self.generation, "rng": pickle.dumps(self.rng.get_state())}

    def load(self, state):
        self.m, self.pc, self.ps, self.C = (np.array(state[k]) for k in ("m", "pc", "ps", "C"))
        self.sigma, self.generation = float(state["sigma"]), int(state["generation"])
        self.rng.set_state(pickle.loads(bytes(state["rng"])))
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))


# ----------------------------------------------------------------------------- simulation

class Evaluator(st.Scorer):
    """Scorer (critic on the first observation) plus rollouts with the frozen policy."""

    def __init__(self, snapshot, config, critic, work, device, batch_envs, placeholder, sim_batch):
        super(Evaluator, self).__init__(snapshot, config, critic, work, device, batch_envs, placeholder)
        torch = self.torch
        from metamorph.algos.ppo.model import Agent
        actor_critic, _ = torch.load(str(snapshot), map_location=self.device, weights_only=False)
        actor_critic.to(self.device)
        actor_critic.eval()
        self.agent = Agent(actor_critic)
        self.sim_batch = sim_batch

    # world-model scoring ------------------------------------------------------

    def use_world(self, folder, name, horizon, noise, seed):
        from wm_train import WorldScorer
        self.world = WorldScorer(folder, name, self.device, horizon=horizon, noise=noise, seed=seed,
                                 policy=self.agent.ac)

    def _first_full_observations(self, ids):
        env = self.make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                 sampled_ids=list(ids), seed=0)
        try:
            self.set_ob_rms(env, self.ob_rms)
            obs = env.reset()
            return {key: obs[key].detach().cpu().numpy().astype(np.float32)
                    for key in ("proprioceptive", "obs_padding_mask", "act_padding_mask", "edges")}
        finally:
            env.close()

    def predict_world(self, bodies):
        """Like predict(), with the world model's estimate of the window return: {name: (estimate,
        ensemble spread of imagined rewards)} for the bodies that build; failures map to None."""
        for body in bodies:
            (self.walkers / "xml" / (body["name"] + ".xml")).write_bytes(body["xml"])
            (self.walkers / "unimal_init" / (body["name"] + ".pkl")).write_bytes(body["pkl"])
        result, rows = {}, []
        obs_parts = []
        for start in range(0, len(bodies), self.batch_envs):
            chunk = bodies[start:start + self.batch_envs]
            try:
                obs_parts.append(self._first_full_observations([b["name"] for b in chunk]))
                rows += [b["name"] for b in chunk]
            except Exception:  # find the body that does not build
                for body in chunk:
                    try:
                        obs_parts.append(self._first_full_observations([body["name"]]))
                        rows.append(body["name"])
                    except Exception as error:
                        result[body["name"]] = None
                        self.failures = getattr(self, "failures", 0) + 1
                        if self.failures <= 3:
                            print("world scorer: {} does not build: {}".format(body["name"], repr(error)[:200]), flush=True)
        self._remove(bodies)
        if rows:
            obs = {key: np.concatenate([o[key] for o in obs_parts]) for key in obs_parts[0]}
            ok = np.isfinite(obs["proprioceptive"]).all(axis=1)
            est, spread = self.world.score(obs)
            for index, name in enumerate(rows):
                result[name] = (float(est[index]), float(spread[index])) if ok[index] else None
        return result

    # critic refit -----------------------------------------------------------

    def _member_values(self, net, prop, mask):
        tokens = prop.reshape(prop.shape[0], self.seq_len, -1).permute(1, 0, 2)
        limbs, _ = net(tokens, mask, {}, None)
        limbs = limbs * (~mask)
        return limbs.sum(dim=1) / (self.seq_len - mask.sum(dim=1))

    def _ensemble(self, prop, mask):
        torch = self.torch
        out = []
        with torch.no_grad():
            for start in range(0, len(prop), 1024):
                p = torch.from_numpy(prop[start:start + 1024]).to(self.device)
                m = torch.from_numpy(mask[start:start + 1024]).to(self.device)
                out.append(np.array([self._member_values(net, p, m).cpu().numpy() for net in self.members]))
        return np.concatenate(out, axis=1) * self.target_sd + self.target_mean  # members x rows, return units

    def refit(self, base, new, epochs, patience, lr, batch, seed, holdout=0.15):
        """Fine-tune every ensemble member from its current weights on the new bodies (the
        searched ones) mixed one to one with the critic's original data, in the original
        target units. A share of the new bodies is held out; each member keeps the epoch that
        ranks them best. Returns a summary (held-out rank correlation and bias before/after)."""
        torch = self.torch
        rng = np.random.RandomState(seed)
        names = np.array(sorted(set(new["names"])))
        rng.shuffle(names)
        held = set(names[:max(2, int(round(len(names) * holdout)))])
        is_held = np.array([n in held for n in new["names"]])
        train_new, val = np.where(~is_held)[0], np.where(is_held)[0]
        standard = lambda y: ((np.asarray(y) - self.target_mean) / self.target_sd).astype(np.float32)

        def judge():
            guess = self._ensemble(new["prop"][val], new["mask"][val]).mean(axis=0)
            truth = new["target"][val]
            return {"rank_correlation": st_spearman(guess, truth), "bias": float(np.mean(guess - truth))}

        before = judge()
        dev = lambda a: torch.from_numpy(a).to(self.device)
        prop = dev(np.concatenate([new["prop"], base["prop"]]))
        mask = dev(np.concatenate([new["mask"], base["mask"]]))
        goal = dev(standard(np.concatenate([new["target"], base["target"]])))
        offset = len(new["target"])
        val_p, val_m, val_t = dev(new["prop"][val]), dev(new["mask"][val]), new["target"][val]
        epochs_used = []
        for index, net in enumerate(self.members):
            member_rng = np.random.RandomState(seed + 101 * (index + 1))
            torch.manual_seed(seed + 101 * (index + 1))
            optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

            def score():
                net.eval()
                with torch.no_grad():
                    guess = self._member_values(net, val_p, val_m).cpu().numpy()
                return st_spearman(guess, val_t)

            best, best_state, stale, used = score(), copy.deepcopy(net.state_dict()), 0, 0
            for epoch in range(epochs):
                rows = np.concatenate([member_rng.permutation(train_new),
                                       offset + member_rng.randint(0, len(base["target"]), size=len(train_new))])
                member_rng.shuffle(rows)
                net.train()
                for begin in range(0, len(rows), batch):
                    chunk = dev(rows[begin:begin + batch])
                    loss = torch.nn.functional.smooth_l1_loss(
                        self._member_values(net, prop[chunk], mask[chunk]), goal[chunk])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                now = score()
                if now > best + 1e-4:
                    best, best_state, stale, used = now, copy.deepcopy(net.state_dict()), 0, epoch + 1
                else:
                    stale += 1
                    if stale >= patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            epochs_used.append(used)
        return {"new_bodies": int(len(names)), "held_out": int(len(held)), "base_rows": int(len(base["target"])),
                "before": before, "after": judge(), "epochs_used": epochs_used}

    def save_critic(self, path, note):
        self.torch.save({"members": [{k: v.cpu() for k, v in net.state_dict().items()} for net in self.members],
                         "target_mean": self.target_mean, "target_sd": self.target_sd, "seq_len": self.seq_len,
                         "note": note}, str(path))

    def load_critic(self, path):
        saved = self.torch.load(str(path), map_location="cpu", weights_only=False)
        for net, state in zip(self.members, saved["members"]):
            net.load_state_dict(state)
            net.to(self.device).eval()

    def _write(self, bodies):
        for body in bodies:
            (self.walkers / "xml" / (body["name"] + ".xml")).write_bytes(body["xml"])
            (self.walkers / "unimal_init" / (body["name"] + ".pkl")).write_bytes(body["pkl"])

    def _remove(self, bodies):
        for body in bodies:
            for path in (self.walkers / "xml" / (body["name"] + ".xml"),
                         self.walkers / "unimal_init" / (body["name"] + ".pkl")):
                if path.exists():
                    path.unlink()

    def simulate(self, bodies, replicates, steps, seed):
        """{name: [window reward sum per replicate]} and the first observation of replicate 0
        ({name: (proprioceptive, padding mask)}) for each body that builds."""
        torch = self.torch
        self._write(bodies)
        returns, first = {}, {}

        def run(chunk, chunk_seed):
            ids = [b["name"] for b in chunk]
            env = self.make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                     sampled_ids=ids, seed=chunk_seed)
            try:
                self.set_ob_rms(env, self.ob_rms)
                out = {name: [] for name in ids}
                for replicate in range(replicates):
                    obs = env.reset()
                    if replicate == 0:
                        prop = obs["proprioceptive"].detach().cpu().numpy().astype(np.float32)
                        mask = obs["obs_padding_mask"].detach().cpu().numpy().astype(bool)
                    window = np.zeros(len(ids))
                    with torch.no_grad():
                        for _ in range(steps):
                            _, action, _ = self.agent.act(obs, num_samples=len(ids))
                            obs, reward, _, _ = env.step(action)
                            window += reward.detach().cpu().numpy().reshape(-1)
                    for index, name in enumerate(ids):
                        out[name].append(float(window[index]))
            finally:
                env.close()
            for index, name in enumerate(ids):
                if all(np.isfinite(out[name])):
                    returns[name] = out[name]
                    first[name] = (prop[index], mask[index])

        try:
            for start in range(0, len(bodies), self.sim_batch):
                chunk = bodies[start:start + self.sim_batch]
                try:
                    run(chunk, seed + start)
                except Exception:  # find the body that does not build
                    for offset, body in enumerate(chunk):
                        try:
                            run([body], seed + start + offset)
                        except Exception:
                            pass
        finally:
            self._remove(bodies)
        return returns, first


# ----------------------------------------------------------------------------- helpers

def make_builder():
    st.add_paths()
    return Builder()


def decode_bodies(codec, builder, codes, names, repair):
    """Body dicts (or {"error"}) for latents."""
    tokens = codec.decode(codes)
    out = []
    for name, token_list in zip(names, tokens):
        try:
            spec = tokens_to_spec(token_list, builder.joint_angles)
            out.append(builder.build(spec, name, repair=repair))
        except BodyError as error:
            out.append({"name": name, "error": str(error)})
        except Exception as error:  # DERL or MuJoCo refused the body
            out.append({"name": name, "error": "{}: {}".format(type(error).__name__, error)})
    return out


def reference_codes(codec, reference, limit):
    """Codes of the reference test bodies (for the per-dimension scale)."""
    selection = st.read_json(Path(reference) / "labels" / "selection.json")
    walker_dir = Path(reference) / "labels" / "eval_walkers"
    names = [b["name"] for b in selection["bodies"]][:limit]
    vectors = []
    for name in names:
        vector = codec.vector((walker_dir / "unimal_init" / (name + ".pkl")).read_bytes())
        if vector is not None:
            vectors.append(vector[1])
    codes = []
    for start in range(0, len(vectors), 256):
        codes.append(codec.encode(vectors[start:start + 256]))
    return np.concatenate(codes)


# ----------------------------------------------------------------------------- roundtrip

def roundtrip(args):
    st.add_paths()
    builder = make_builder()
    from tools.pkl_2_vec_new import pkl_to_vec
    codec = LatentCodec(args.vae, args.device) if args.vae else None
    bodies = []
    walker_dir = Path(args.walker_dir)
    for path in sorted((walker_dir / "unimal_init").glob("*.pkl"))[:args.limit]:
        if not path.stem.startswith("placeholder"):
            bodies.append((path.stem, path.read_bytes()))
    if args.random:
        from derl.envs.morphology import SymmetricUnimal
        random.seed(args.seed), np.random.seed(args.seed)
        made = 0
        while made < args.random:
            unimal = SymmetricUnimal("random{:04d}".format(made))
            for _ in range(random.randint(1, 6)):
                if unimal.num_limbs < builder.cfg.LIMB.MAX_LIMBS:
                    unimal.grow_limb()
            if unimal.num_limbs < 2:
                continue
            unimal.save_random(str(builder.scratch), str(builder.scratch))
            path = builder.scratch / (unimal.id + ".pkl")
            bodies.append((unimal.id, path.read_bytes()))
            path.unlink(), (builder.scratch / (unimal.id + ".xml")).unlink()
            made += 1
    report = {"bodies": len(bodies), "direct": Counter(), "vae": Counter(), "examples": []}
    vectors = []
    for name, pkl_bytes in bodies:
        try:
            vec, mask = pkl_to_vec(pickle.loads(pkl_bytes))
        except (ValueError, KeyError, IndexError):
            report["direct"]["outside the VAE's range"] += 1
            continue
        vectors.append((name, vec.numpy(), vec.float().masked_fill(mask == 0, 0)))
        try:
            spec = tokens_to_spec(tokens_from_vec(vec.numpy()), builder.joint_angles)
            rebuilt = builder.build(spec, name + "_rt")
            vec2, _ = pkl_to_vec(pickle.loads(rebuilt["pkl"]))
            same = compare_bodies(vec.numpy(), vec2.numpy())
            report["direct"]["same body" if same else "different body"] += 1
            if not same and len(report["examples"]) < 5:
                report["examples"].append({"name": name, "kind": "direct differs"})
        except Exception as error:
            reason = str(error).split(" ")[0] if isinstance(error, BodyError) else type(error).__name__
            report["direct"]["failed: " + str(error)[:60]] += 1
            if len(report["examples"]) < 5:
                report["examples"].append({"name": name, "kind": "direct failed", "error": str(error)[:200], "reason": reason})
    if codec is not None and vectors:
        codes = codec.encode([v[2] for v in vectors])
        tokens = codec.decode(codes)
        for (name, vec, _), token_list in zip(vectors, tokens):
            outcome = None
            for repair in (False, True):  # exact twins first, then near-twins made exact
                try:
                    spec = tokens_to_spec([dict(t) for t in token_list], builder.joint_angles)
                    rebuilt = builder.build(spec, name + "_vae", repair=repair)
                    vec2, _ = pkl_to_vec(pickle.loads(rebuilt["pkl"]))
                    same = compare_bodies(vec, vec2.numpy())
                    outcome = ("same body" if same else "valid, different body") + (" (repaired)" if repair else "")
                    break
                except Exception as error:
                    outcome = "failed: " + str(error)[:60]
            report["vae"][outcome] += 1
    report["direct"], report["vae"] = dict(report["direct"]), dict(report["vae"])
    print(json.dumps(report, indent=1))
    if args.out:
        st.write_json(args.out, report)


# ----------------------------------------------------------------------------- run

def run(args):
    # resolve now: building the scorer below changes the working directory
    extra_obs = [str(Path(p).resolve()) for p in args.extra_obs]
    for folder in extra_obs:
        if not list(Path(folder).glob("obs/gen_*.npz")):
            raise SystemExit("--extra-obs: no obs/gen_*.npz in " + folder)
    st.add_paths()
    out = Path(args.out).resolve()
    (out / "bodies" / "xml").mkdir(parents=True, exist_ok=True)
    (out / "bodies" / "unimal_init").mkdir(parents=True, exist_ok=True)
    (out / "obs").mkdir(exist_ok=True)
    plan = Path(args.plan).resolve()
    policy = args.policy or (plan / "best_policy").read_text().strip()
    snapshot, config, critic = st.policy_files(plan, policy)
    reference = Path(args.reference).resolve()

    codec = LatentCodec(Path(args.vae).resolve(), "cpu")

    # start body: the best tested body by its earlier simulated return, unless named
    test_rows = st.load_rows(plan / "policies" / policy / "test.jsonl")
    tested = st.body_returns(test_rows)
    start_name = args.start or max(tested, key=lambda k: tested[k][0])
    start_dir = Path(args.start_walkers).resolve() if args.start_walkers else reference / "labels" / "eval_walkers"
    start_body = st.read_body(start_dir, start_name)

    evaluator = Evaluator(snapshot, config, critic, out / "work", args.device, args.batch_envs,
                          start_body, args.sim_batch)
    builder = Builder()  # after the Scorer: same DERL modules as the environment uses

    config_path = out / "config.json"
    if not config_path.exists() and args.like:
        # the same search as an earlier run (start, latent space, settings), with this run's
        # seed and scorer
        like = Path(args.like).resolve(strict=True)
        settings = st.read_json(like / "config.json")
        settings.update({"seed": args.seed, "scorer": args.scorer, "like": str(like)})
        if args.prescreen_override:
            settings["prescreen"] = args.prescreen_override
        if args.scorer == "wm":
            settings.update({"wm": str(Path(args.wm).resolve(strict=True)), "wm_name": args.wm_name,
                             "wm_horizon": args.wm_horizon, "wm_noise": args.wm_noise,
                             "refit_every": 0, "refit_at_start": False, "pessimism": 0.0})
        if settings["start"] != start_name:
            raise SystemExit("--like run started from {}; pass --start {}".format(settings["start"], settings["start"]))
        import shutil
        shutil.copy(str(like / "space.npz"), str(out / "space.npz"))
        st.write_json(config_path, settings)
    if not config_path.exists():
        scale_codes = reference_codes(codec, reference, args.scale_bodies)
        scale = np.maximum(scale_codes.std(axis=0), 1e-3)
        z0 = codec.encode([codec.vector(start_body["pkl"])[1]])[0]
        np.savez(str(out / "space.npz"), z0=z0, scale=scale)
        st.write_json(config_path, {
            "mode": args.mode, "lam": args.lam, "prescreen": args.prescreen, "pessimism": args.pessimism,
            "sigma0": args.sigma0, "generations": args.generations, "replicates": args.replicates,
            "steps": args.steps, "repair": args.repair, "seed": args.seed, "monitor": args.monitor,
            "extra_top": args.extra_top, "extra_replicates": args.extra_replicates,
            "refit_every": args.refit_every, "refit_at_start": args.refit_at_start,
            "extra_obs": extra_obs, "refit_epochs": args.refit_epochs,
            "refit_patience": args.refit_patience, "refit_lr": args.refit_lr, "refit_batch": args.refit_batch,
            "policy": policy, "snapshot": str(snapshot), "config": str(config), "critic": str(critic),
            "vae": str(Path(args.vae).resolve()), "reference": str(reference),
            "start": start_name, "start_return_before": tested.get(start_name),
            "scale_bodies": int(len(scale_codes)), "scale_median": float(np.median(scale)),
            "scorer": args.scorer, "wm": str(Path(args.wm).resolve()) if args.wm else None,
            "wm_name": args.wm_name, "wm_horizon": args.wm_horizon, "wm_noise": args.wm_noise})
    settings = st.read_json(config_path)
    space = np.load(str(out / "space.npz"))
    z0, scale = space["z0"], space["scale"]
    mode, lam = settings["mode"], settings["lam"]
    n_candidates = lam * settings["prescreen"] if mode == "screen" else lam

    if settings.get("scorer") == "wm":
        evaluator.use_world(settings["wm"], settings.get("wm_name", "wm"), settings.get("wm_horizon", 32),
                            settings.get("wm_noise", 4), settings["seed"])
        print("scorer: world model {} (H{}, {} noise draws)".format(
            Path(settings["wm"]) / settings.get("wm_name", "wm"), settings.get("wm_horizon", 32),
            settings.get("wm_noise", 4)), flush=True)
    es = CMAES(len(z0), settings["sigma0"], lam, settings["seed"])
    state_path = out / "cma_state.npz"
    if state_path.exists():
        es.load(dict(np.load(str(state_path), allow_pickle=False)))
        print("resumed at generation", es.generation, flush=True)
    else:
        check = decode_bodies(codec, builder, z0[None], ["start_decoded"], settings["repair"])[0]
        same = ("error" not in check and compare_bodies(
            codec.vector(start_body["pkl"])[0].numpy(), codec.vector(check["pkl"])[0].numpy()))
        print("start {}: decoded start code is {}".format(
            start_name, "the same body" if same else check.get("error", "a different body")), flush=True)

    latest_critic = out / "critic_latest.pt"
    if latest_critic.exists():
        evaluator.load_critic(latest_critic)
        print("critic: loaded the refitted ensemble from", latest_critic.name, flush=True)
    refit_every, base_data = settings.get("refit_every", 0), None

    def maybe_refit(g):
        nonlocal base_data
        due = (refit_every and g > 0 and g % refit_every == 0) or (
            g == 0 and settings.get("refit_at_start") and not latest_critic.exists())
        if not due:
            return
        new = load_search_data(list(settings.get("extra_obs", [])) + [str(out)])
        if len(set(new["names"])) < REFIT_MIN_BODIES:
            print("generation {}: {} simulated bodies, too few to refit".format(g, len(new["target"])), flush=True)
            return
        if base_data is None:
            base_data = load_base_data(plan, policy)
        t = time.time()
        summary = evaluator.refit(base_data, new, settings["refit_epochs"], settings["refit_patience"],
                                  settings["refit_lr"], settings["refit_batch"], seed=settings["seed"] * 1000 + g)
        evaluator.save_critic(latest_critic, "refit before generation {}".format(g))
        summary.update({"generation": g, "seconds": round(time.time() - t, 1)})
        with open(str(out / "refits.jsonl"), "a") as stream:
            stream.write(json.dumps(summary) + "\n")
        print("refit before gen {}: {} new bodies; held-out rank corr {:.2f} -> {:.2f}, bias {:.0f} -> {:.0f} ({:.0f}s)".format(
            g, summary["new_bodies"], summary["before"]["rank_correlation"], summary["after"]["rank_correlation"],
            summary["before"]["bias"], summary["after"]["bias"], summary["seconds"]), flush=True)

    candidates_log = open(str(out / "candidates.jsonl"), "a")
    generations_log = open(str(out / "generations.jsonl"), "a")
    sim_cache = {}  # xml digest -> returns (a body decoded twice is simulated once)
    while es.generation < settings["generations"]:
        g = es.generation
        maybe_refit(g)
        t0 = time.time()
        x, y = es.ask(n_candidates)
        names = ["g{:03d}c{:03d}".format(g, k) for k in range(n_candidates)]
        bodies = decode_bodies(codec, builder, z0 + scale * x, names, settings["repair"])
        valid = [k for k, b in enumerate(bodies) if "error" not in b]
        t_decode = time.time() - t0

        critic_score = {}
        if mode in ("screen", "critic") and valid:
            unique = {}
            for k in valid:
                unique.setdefault(digest(bodies[k]["xml"]), bodies[k])
            predicted = (evaluator.predict_world if settings.get("scorer") == "wm" else evaluator.predict)(
                list(unique.values()))
            for k in valid:
                value = predicted.get(unique[digest(bodies[k]["xml"])]["name"])
                if value is not None:
                    critic_score[k] = (value[0], value[1], value[0] - settings["pessimism"] * value[1])
        t_critic = time.time() - t0 - t_decode

        if mode == "screen":
            # the lam best distinct bodies by critic (latents that decode to the same body
            # would spend simulations on one body)
            to_simulate, chosen = [], set()
            for k in sorted(critic_score, key=lambda k: -critic_score[k][2]):
                key = digest(bodies[k]["xml"])
                if key not in chosen:
                    chosen.add(key)
                    to_simulate.append(k)
                if len(to_simulate) == lam:
                    break
        elif mode == "sim":
            to_simulate = valid
        else:
            to_simulate = sorted(critic_score, key=lambda k: -critic_score[k][2])[:settings["monitor"]]

        sim = {}
        pending = {}
        new_obs = []
        for k in to_simulate:
            key = digest(bodies[k]["xml"])
            if key in sim_cache:
                sim[k] = sim_cache[key]
            else:
                pending.setdefault(key, []).append(k)
        if pending:
            batch = [bodies[ks[0]] for ks in pending.values()]
            returns, first = evaluator.simulate(batch, settings["replicates"], settings["steps"],
                                                seed=settings["seed"] * 100003 + g * 1009)
            for key, ks in pending.items():
                body = bodies[ks[0]]
                if body["name"] not in returns:
                    continue
                sim_cache[key] = returns[body["name"]]
                for k in ks:
                    sim[k] = returns[body["name"]]
                (out / "bodies" / "xml" / (body["name"] + ".xml")).write_bytes(body["xml"])
                (out / "bodies" / "unimal_init" / (body["name"] + ".pkl")).write_bytes(body["pkl"])
                new_obs.append((key, body["name"], first[body["name"]]))
        t_sim = time.time() - t0 - t_decode - t_critic

        # the best few distinct bodies of this generation get more replicates before CMA-ES
        # sees them (two replicates let a lucky body through)
        extra_done = []
        top, more = settings.get("extra_top", 0), settings.get("extra_replicates", 0)
        if top and more and sim:
            first_k = {}
            for k in sim:
                first_k.setdefault(digest(bodies[k]["xml"]), k)
            ranked = sorted(first_k, key=lambda key: -np.mean(sim_cache[key]))[:top]
            targets = [key for key in ranked if len(sim_cache[key]) < settings["replicates"] + more]
            if targets:
                copies = []  # one replicate per copy: the copies run side by side
                for key in targets:
                    body = bodies[first_k[key]]
                    copies += [dict(body, name="{}x{}".format(body["name"], j)) for j in range(more)]
                extra, _ = evaluator.simulate(copies, 1, settings["steps"],
                                              seed=settings["seed"] * 100003 + g * 1009 + 500009)
                for key in targets:
                    body = bodies[first_k[key]]
                    values = [v for j in range(more) for v in extra.get("{}x{}".format(body["name"], j), [])]
                    if not values:
                        continue
                    sim_cache[key] = list(sim_cache[key]) + values
                    for k in sim:
                        if digest(bodies[k]["xml"]) == key:
                            sim[k] = sim_cache[key]
                    (out / "bodies" / "xml" / (body["name"] + ".xml")).write_bytes(body["xml"])
                    (out / "bodies" / "unimal_init" / (body["name"] + ".pkl")).write_bytes(body["pkl"])
                    extra_done.append(body["name"])
        if new_obs:
            np.savez_compressed(str(out / "obs" / "gen_{:03d}.npz".format(g)),
                                names=np.array([name for _, name, _ in new_obs]),
                                proprioceptive=np.stack([o[0] for _, _, o in new_obs]),
                                obs_padding_mask=np.stack([o[1] for _, _, o in new_obs]),
                                returns=np.array([np.mean(sim_cache[key]) for key, _, _ in new_obs]))
        t_extra = time.time() - t0 - t_decode - t_critic - t_sim

        # the lam samples CMA-ES learns from, with their fitness
        if mode in ("screen", "sim"):
            ranked_set = [k for k in to_simulate if k in sim]
            fitness = {k: float(np.mean(sim[k])) for k in ranked_set}
        else:
            ranked_set = sorted(critic_score, key=lambda k: -critic_score[k][2])[:lam]
            fitness = {k: critic_score[k][2] for k in ranked_set}
        update = list(ranked_set)
        fill = [k for k in range(n_candidates) if k not in fitness]  # invalid or unscored: worst
        update += fill[:max(0, lam - len(update))]
        update = update[:lam]
        if len(update) < es.mu:
            print("generation {}: only {} usable samples; stopping".format(g, len(update)), flush=True)
            break
        es.tell(y[update], [fitness.get(k, -np.inf) for k in update])

        for k, body in enumerate(bodies):
            candidates_log.write(json.dumps({
                "generation": g, "name": body["name"], "valid": "error" not in body,
                "error": body.get("error"), "n_limbs": body.get("n_limbs"),
                "critic": critic_score.get(k, (None, None, None))[0],
                "critic_spread": critic_score.get(k, (None, None, None))[1],
                "simulated": k in sim, "returns": sim.get(k), "used": k in update}) + "\n")
        candidates_log.flush()
        sim_values = [float(np.mean(v)) for v in sim.values()]
        record = {
            "generation": g, "sigma": es.sigma, "valid": len(valid), "candidates": n_candidates,
            "distinct_valid": len({digest(bodies[k]["xml"]) for k in valid}),
            "simulated": len(sim), "sim_best": max(sim_values) if sim_values else None,
            "sim_mean": float(np.mean(sim_values)) if sim_values else None,
            "critic_best": max((v[0] for v in critic_score.values()), default=None),
            "critic_vs_sim": [[critic_score[k][0], float(np.mean(sim[k]))] for k in sim if k in critic_score],
            "extra_replicated": extra_done,
            "seconds": {"decode": round(t_decode, 1), "critic": round(t_critic, 1), "sim": round(t_sim, 1),
                        "extra": round(t_extra, 1), "total": round(time.time() - t0, 1)}}
        generations_log.write(json.dumps(record) + "\n")
        generations_log.flush()
        np.savez(str(state_path), **{k: (np.frombuffer(v, dtype=np.uint8) if isinstance(v, bytes) else v)
                                     for k, v in es.state().items()})
        print("gen {:3d}  sigma {:.3f}  valid {:3d}/{}  sim best {}  mean {}  critic best {}  {:.0f}s".format(
            g, es.sigma, len(valid), n_candidates,
            "{:.1f}".format(record["sim_best"]) if sim_values else "-",
            "{:.1f}".format(record["sim_mean"]) if sim_values else "-",
            "{:.1f}".format(record["critic_best"]) if record["critic_best"] is not None else "-",
            time.time() - t0), flush=True)
    candidates_log.close(), generations_log.close()

    # final check: the best distinct simulated bodies and the start body, more replicates
    if not (out / "final.json").exists():
        rows = [json.loads(line) for line in open(str(out / "candidates.jsonl"))]
        rows = [r for r in rows if r["simulated"] and r["returns"]]
        by_body = {}  # one row per distinct body: the one with the most replicates
        for r in rows:
            xml_path = out / "bodies" / "xml" / (r["name"] + ".xml")
            if not xml_path.exists():
                continue
            key = digest(xml_path.read_bytes())
            if key not in by_body or len(r["returns"]) >= len(by_body[key]["returns"]):
                by_body[key] = r
        finalists = sorted(by_body.values(), key=lambda r: -np.mean(r["returns"]))[:args.final_top]
        bodies = [st.read_body(out / "bodies", r["name"]) for r in finalists]
        start_copy = dict(start_body, name="start_" + start_name)
        returns, _ = evaluator.simulate(bodies + [start_copy], args.final_replicates, settings["steps"],
                                        seed=settings["seed"] * 7919 + 17)
        final = {"start": start_name, "start_returns": returns.get(start_copy["name"]), "bodies": []}
        for r in finalists:
            final["bodies"].append({"name": r["name"], "generation": r["generation"], "n_limbs": r["n_limbs"],
                                    "critic": r["critic"], "search_returns": r["returns"],
                                    "final_returns": returns.get(r["name"])})
        st.write_json(out / "final.json", final)
        print(json.dumps({"start": [start_name, np.mean(final["start_returns"]) if final["start_returns"] else None],
                          "best": [(b["name"], round(float(np.mean(b["final_returns"])), 1))
                                   for b in final["bodies"] if b["final_returns"]][:5]}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("roundtrip", help="check body -> tokens -> body, and through the VAE")
    p.add_argument("--walker-dir", required=True)
    p.add_argument("--vae")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--random", type=int, default=0, help="also this many random DERL bodies")
    p.add_argument("--repair", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    p.set_defaults(func=roundtrip)

    p = sub.add_parser("run", help="CMA-ES in the latent space")
    p.add_argument("--reference", required=True, help="critic40-style folder: labels/selection.json, eval_walkers")
    p.add_argument("--plan", required=True)
    p.add_argument("--policy")
    p.add_argument("--vae", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("screen", "sim", "critic"), default="screen")
    p.add_argument("--lam", type=int, default=32, help="samples CMA-ES learns from per generation")
    p.add_argument("--prescreen", type=int, default=4, help="screen mode: candidates per simulated body")
    p.add_argument("--scorer", choices=("critic", "wm"), default="critic",
                   help="what screens the candidates: the fitted critic, or a world model (wm_train.py)")
    p.add_argument("--wm", help="scorer wm: the wm_data.py folder holding the model")
    p.add_argument("--wm-name", default="wm", help="scorer wm: the model's subfolder")
    p.add_argument("--wm-horizon", type=int, default=32)
    p.add_argument("--wm-noise", type=int, default=4)
    p.add_argument("--like", help="copy an earlier run's settings, start and latent space (seed and scorer from here)")
    p.add_argument("--prescreen-override", type=int, default=0, help="with --like: candidates per simulated body")
    p.add_argument("--pessimism", type=float, default=0.0, help="critic score = mean - this * ensemble spread")
    p.add_argument("--sigma0", type=float, default=0.3, help="in units of the reference codes' spread")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--replicates", type=int, default=2)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--monitor", type=int, default=4, help="critic mode: simulated per generation, for the record")
    p.add_argument("--repair", action="store_true", help="accept near-twins, copying parameters across")
    p.add_argument("--start", help="start body name (default: best tested body)")
    p.add_argument("--start-walkers", help="walker dir holding the start body")
    p.add_argument("--scale-bodies", type=int, default=2000)
    p.add_argument("--final-top", type=int, default=10)
    p.add_argument("--final-replicates", type=int, default=8)
    p.add_argument("--extra-top", type=int, default=0,
                   help="re-simulate this many of each generation's best distinct bodies")
    p.add_argument("--extra-replicates", type=int, default=0, help="replicates added to each of those")
    p.add_argument("--refit-every", type=int, default=0, help="refit the critic every this many generations (0: never)")
    p.add_argument("--refit-at-start", action="store_true", help="refit before the first generation")
    p.add_argument("--extra-obs", nargs="*", default=[], help="earlier run folders whose simulated bodies join the refit")
    p.add_argument("--refit-epochs", type=int, default=30)
    p.add_argument("--refit-patience", type=int, default=5)
    p.add_argument("--refit-lr", type=float, default=1e-4)
    p.add_argument("--refit-batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-envs", type=int, default=32)
    p.add_argument("--sim-batch", type=int, default=32)
    p.set_defaults(func=run)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

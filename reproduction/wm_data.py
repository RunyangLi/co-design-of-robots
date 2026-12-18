#!/usr/bin/env python3
"""Transitions of the frozen generalist policy on many bodies, to train a body-conditioned world model.

Every body is rolled out once for STEPS steps from reset with the policy's own stochastic actions
(fixed std, as in the window_reward_sum metric; resets inside the window are kept and flagged).
Each limb token of the MetaMorph observation (52 numbers) splits into a part the body's model fixes
(35: masses, shapes, frames, joint ranges, axes, gears) and a state part (17: positions, orientations,
velocities, joint angles and speeds); see body_gradient.static_mask. The fixed part is saved once per
body, the state part at every step.

prepare  Gather the bodies into one walker folder (symlinks), add bodies decoded from the VAE latent
         around some bases, encode every body to its VAE latent (posterior mean, as the CMA-ES search
         and the clustering did), and write OUT/manifest.jsonl (one line per body, in collection order),
         OUT/latents.npz (uid, z [N, 352], has_z) and OUT/policy.json.
         Sources under BASE (each skipped with a note if absent):
           plan     critic_plan/bodies             bodies of the 40 clusters, labelled for the critic
           lat      latent neighbours: z_base + sigma * scale * N(0, I), decoded and built as the CMA-ES
                    search does (scale: per-dimension spread of the reference codes, latent_search's
                    space.npz), around the pilot bodies, the best CMA-ES bodies and random plan bodies;
                    each base itself is included (sigma 0)
           test     critic40/labels                held out from every policy and critic so far
           planvar  critic_plan/bodies_variants    attribute-scaled variants
           testvar  critic_plan/test_variants
           cma      latent_search/*/bodies         every body CMA-ES simulated
collect  Roll out the bodies of shards k with k % PARTS == PART (BATCH bodies a shard); each shard goes
         to OUT/shards/shard_KKKKK.npz. Shards already written are skipped, so a stopped worker resumes.
summary  What is done, by source, and the 200-step returns against the labels of earlier runs.

Shard arrays (B bodies, T steps, L = MAX_LIMBS, A = action width):
  uid [B]; static [B, L*35] and dyn [B, T+1, L*17]: the normalised observation's fixed and state
  entries (columns of OUT/meta.json "static_index" / "state_index" of the flat L*52 vector);
  obs_padding_mask [B, L], act_padding_mask [B, A], edges [B, E]; action [B, T, A] as sampled (the
  simulator clips to the actuator range), mu [B, T, A] float16; reward, done, timeout [B, T];
  value [B, T+1] (the policy's critic); static_drift [B]: largest change of the fixed entries in the
  rollout (should be 0). After a step with done, dyn[:, t+1] is the first observation of a new episode.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body_gradient as bg  # noqa: E402  (adds derl, metamorph and the repo root to sys.path)

ROOT = bg.ROOT
SOURCES = ("plan", "lat", "test", "planvar", "testvar", "cma")


def pkl_of(xml_path):
    """A body file's unimal_init pickle (the environment reads the body's metadata from it)."""
    xml_path = Path(xml_path)
    return xml_path.parent.parent / "unimal_init" / (xml_path.stem + ".pkl")


def read_json(path):
    with open(str(path)) as stream:
        return json.load(stream)


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(str(path)) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def label_table(rows):
    """name -> list of window_reward_sum over the rows (replicates)."""
    table = defaultdict(list)
    for row in rows:
        if row.get("window_reward_sum") is not None:
            table[row["name"]].append(float(row["window_reward_sum"]))
    return table


# ----------------------------------------------------------------------------- prepare

def selection_source(folder, source, labels):
    """Entries for a critic_sets-style folder: selection.json and eval_walkers/xml."""
    folder = Path(folder)
    if not (folder / "selection.json").is_file():
        print("{}: no {}/selection.json, skipped".format(source, folder))
        return []
    out = []
    for body in read_json(folder / "selection.json")["bodies"]:
        path = folder / "eval_walkers" / "xml" / (body["name"] + ".xml")
        if not path.is_file():
            continue
        entry = {"uid": "{}__{}".format(source, body["name"]), "source": source, "name": body["name"],
                 "xml": str(path.resolve()), "cluster": body.get("cluster"), "role": body.get("role")}
        if "base" in body:
            entry["base_name"] = body["base"]
        got = labels.get(body["name"])
        if got:
            entry["label"], entry["label_n"] = float(np.mean(got)), len(got)
        out.append(entry)
    print("{}: {} bodies from {}".format(source, len(out), folder))
    return out


def cma_source(base):
    out = []
    for run in sorted(Path(base, "latent_search").glob("*")):
        xml_dir = run / "bodies" / "xml"
        if not xml_dir.is_dir():
            continue
        returns = {}
        for row in read_rows(run / "candidates.jsonl"):
            if row.get("simulated") and row.get("returns"):
                old = returns.get(row["name"])
                if old is None or len(row["returns"]) >= len(old):
                    returns[row["name"]] = [float(r) for r in row["returns"]]
        count = 0
        for path in sorted(xml_dir.glob("*.xml")):
            name = path.stem
            entry = {"uid": "cma_{}__{}".format(run.name, name), "source": "cma", "name": name,
                     "run": run.name, "xml": str(path.resolve())}
            if name in returns:
                entry["label"], entry["label_n"] = float(np.mean(returns[name])), len(returns[name])
            out.append(entry)
            count += 1
        print("cma: {} bodies from {}".format(count, run))
    return out


def pilot_bases(base):
    out, seen = [], set()
    for path in sorted(Path(base, "finetune_pilot").glob("*/walkers/xml/*.xml")):
        if path.stem not in seen:
            seen.add(path.stem)
            out.append({"uid": "pilot__" + path.stem, "source": "pilot", "name": path.stem,
                        "xml": str(path.resolve())})
    print("pilot: {} bases".format(len(out)))
    return out


def encode_all(codec, entries, batch=256):
    """VAE posterior-mean code of each entry's body (from its pickle); rows of NaN where it has none."""
    z = np.full((len(entries), codec.dim), np.nan, dtype=np.float32)
    rows, vectors = [], []
    for i, entry in enumerate(entries):
        vector = codec.vector(Path(entry["pkl"]).read_bytes())
        if vector is not None:
            rows.append(i)
            vectors.append(vector[1])
    for start in range(0, len(vectors), batch):
        z[rows[start:start + batch]] = codec.encode(vectors[start:start + batch])
    return z


def body_key(codec, pkl_bytes):
    """What the VAE sees of a body, rounded as latent_bodies.compare_bodies rounds it (None: not encodable)."""
    from latent_bodies import DENSITY, GEAR, HEIGHT, _denorm, tokens_from_vec
    vector = codec.vector(pkl_bytes)
    if vector is None:
        return None
    key = []
    for t in tokens_from_vec(vector[0].numpy()):
        key.append((t["theta"], t["phi"], t["bit_x"], t["bit_y"], t["eos"], t["depth"], t["torso_vertical"],
                    t["attach_mid"], round(_denorm(t["height"], HEIGHT), 2), round(_denorm(t["density"], DENSITY)),
                    t["range_x"] if t["bit_x"] else None, t["range_y"] if t["bit_y"] else None,
                    round(_denorm(t["gear_x"], GEAR)) if t["bit_x"] else None,
                    round(_denorm(t["gear_y"], GEAR)) if t["bit_y"] else None))
    return tuple(key)


def lat_source(bases, base_z, codec, builder, space, args, walkers, rng):
    """Bodies decoded from latents around each base (and the base itself), written to the walker folder."""
    from latent_bodies import BodyError, tokens_to_spec
    out, tried, failed, repeated = [], 0, 0, 0
    for base, z0 in zip(bases, base_z):
        out.append(dict(base, uid="lat__{}__0".format(base["uid"]), source="lat", base_uid=base["uid"],
                        sigma=0.0, label=base.get("label"), label_n=base.get("label_n")))
        seen = {body_key(codec, Path(base["pkl"]).read_bytes())}
        index = 0
        for sigma in args.lat_sigmas:
            draws = z0[None] + sigma * space * rng.standard_normal((args.lat_tries * args.lat_per_sigma, len(z0)))
            kept = 0
            for z, tokens in zip(draws, codec.decode(draws)):
                if kept == args.lat_per_sigma:
                    break
                tried += 1
                index += 1
                uid = "lat__{}__{}".format(base["uid"], index)
                try:
                    body = builder.build(tokens_to_spec(tokens, builder.joint_angles), uid, repair=args.repair)
                except BodyError:
                    failed += 1
                    continue
                except Exception:  # DERL or MuJoCo refused the body
                    failed += 1
                    continue
                key = body_key(codec, body["pkl"])
                if key is None or key in seen:  # not encodable, or a body already in this neighbourhood
                    repeated += 1
                    continue
                seen.add(key)
                xml, pkl = walkers / "xml" / (uid + ".xml"), walkers / "unimal_init" / (uid + ".pkl")
                xml.write_bytes(body["xml"])
                pkl.write_bytes(body["pkl"])
                out.append({"uid": uid, "source": "lat", "name": uid, "base_uid": base["uid"], "sigma": sigma,
                            "xml": str(xml.resolve()), "pkl": str(pkl.resolve()), "n_limbs": body["n_limbs"],
                            "z_drawn": [round(float(x), 5) for x in z]})
                kept += 1
    print("lat: {} bodies around {} bases ({} decodes tried, {} invalid, {} repeats)".format(
        len(out), len(bases), tried, failed, repeated))
    return out


def prepare(args):
    base, out = args.base.resolve(strict=True), args.out.resolve()
    walkers = out / "walkers"
    for sub in ("xml", "unimal_init", "tmp_samples"):
        (walkers / sub).mkdir(parents=True, exist_ok=True)
    if not (walkers / "tmp_samples" / "xml").exists():
        os.symlink("../xml", str(walkers / "tmp_samples" / "xml"))
    if (out / "manifest.jsonl").exists():
        raise SystemExit("{} exists; collect from it, or remove it to prepare again".format(out / "manifest.jsonl"))
    rng = np.random.default_rng(args.seed)

    policy_dir = base / "critic_plan" / "policies" / args.policy
    snapshot = Path((policy_dir / "snapshot").read_text().strip()).resolve(strict=True)
    config = Path((policy_dir / "config").read_text().strip()).resolve(strict=True)
    plan_labels = label_table(read_rows(policy_dir / "train.jsonl"))
    planvar_labels = label_table(read_rows(policy_dir / "train_variants.jsonl"))
    test_labels = label_table(read_rows(policy_dir / "test.jsonl"))
    testvar_labels = label_table(read_rows(policy_dir / "test_variants.jsonl"))

    parts = {}
    parts["plan"] = selection_source(base / "critic_plan" / "bodies", "plan", plan_labels)
    parts["test"] = selection_source(base / args.reference / "labels", "test", test_labels)
    parts["planvar"] = selection_source(base / "critic_plan" / "bodies_variants", "planvar", planvar_labels)
    parts["testvar"] = selection_source(base / "critic_plan" / "test_variants", "testvar", testvar_labels)
    parts["cma"] = cma_source(base)
    pilots = pilot_bases(base)
    for key, entries in list(parts.items()) + [("pilot", pilots)]:
        kept = []
        for entry in entries:
            pkl = pkl_of(entry["xml"])
            if pkl.is_file():
                entry["pkl"] = str(pkl.resolve())
                kept.append(entry)
        if len(kept) < len(entries):
            print("{}: {} bodies without a unimal_init pickle dropped".format(key, len(entries) - len(kept)))
        entries[:] = kept

    from latent_bodies import Builder, LatentCodec
    vae = args.vae
    if vae is None:
        for cfg_path in sorted(Path(base, "latent_search").glob("*/config.json")):
            vae = read_json(cfg_path).get("vae")
            if vae:
                break
    if not vae:
        raise SystemExit("no --vae and none in latent_search/*/config.json")
    spaces = sorted(Path(base, "latent_search").glob("*/space.npz"))
    if not spaces:
        raise SystemExit("no latent_search/*/space.npz for the per-dimension latent scale")
    space = np.load(str(spaces[0]))["scale"].astype(np.float64)
    print("vae {}; latent scale from {} (median {:.3f})".format(vae, spaces[0], float(np.median(space))))
    codec = LatentCodec(Path(vae).resolve(strict=True), args.device)
    builder = Builder()

    cma_ranked = sorted([e for e in parts["cma"] if e.get("label_n", 0) >= 2], key=lambda e: -e["label"])
    plan_pick = [parts["plan"][i] for i in rng.permutation(len(parts["plan"]))[:args.lat_plan]]
    bases = pilots + cma_ranked[:args.lat_cma] + plan_pick
    base_z = encode_all(codec, bases)
    usable = ~np.isnan(base_z).any(axis=1)
    bases, base_z = [b for b, ok in zip(bases, usable) if ok], base_z[usable]
    parts["lat"] = lat_source(bases, base_z, codec, builder, space, args, walkers, rng)

    manifest = []
    for source in SOURCES:
        if args.limit:
            parts[source] = parts[source][:args.limit]
        manifest += parts[source]
    seen = set()
    for entry in manifest:
        if entry["uid"] in seen:
            raise SystemExit("duplicate uid " + entry["uid"])
        seen.add(entry["uid"])
        for sub, key, ext in (("xml", "xml", ".xml"), ("unimal_init", "pkl", ".pkl")):
            link = walkers / sub / (entry["uid"] + ext)
            if not link.exists() and not link.is_symlink():
                os.symlink(entry[key], str(link))
    z = encode_all(codec, manifest)
    has = ~np.isnan(z).any(axis=1)
    np.savez(str(out / "latents.npz"), uid=np.array([e["uid"] for e in manifest]), z=np.nan_to_num(z), has_z=has,
             scale=space)
    print("latents: {} of {} bodies encoded".format(int(has.sum()), len(manifest)))
    with open(str(out / "manifest.jsonl"), "w") as stream:
        for entry in manifest:
            stream.write(json.dumps(entry) + "\n")
    (out / "policy.json").write_text(json.dumps({"name": args.policy, "snapshot": str(snapshot),
                                                 "config": str(config), "vae": str(vae)}, indent=1) + "\n")
    counts = {s: len(parts[s]) for s in SOURCES}
    print("manifest: {} bodies {}".format(len(manifest), counts))


# ----------------------------------------------------------------------------- collect

def collect(args):
    out = args.out.resolve(strict=True)
    manifest = read_rows(out / "manifest.jsonl")
    policy = read_json(out / "policy.json")
    snapshot = Path(args.snapshot or policy["snapshot"]).resolve(strict=True)
    config = Path(args.config or policy["config"]).resolve(strict=True)
    shard_dir = out / "shards"
    shard_dir.mkdir(exist_ok=True)
    os.chdir(str(ROOT / "metamorph"))  # config asset paths are relative to it

    import random
    import torch
    from metamorph.config import cfg
    cfg.merge_from_file(str(config))
    if not cfg.LOKI.FINETUNE:
        raise SystemExit("The run was not trained with LOKI.FINETUNE True; environments would differ")
    if cfg.MIRROR_DATA_AUG:
        raise SystemExit("MIRROR_DATA_AUG reorders limbs; not handled")
    cfg.CRITIC.ATTRIBUTE_JITTER = 0.0  # bodies as written (variants are written scaled)
    cfg.OUT_DIR = str(out / "cfg_out")
    cfg.DEVICE = args.device
    cfg.ENV.WALKER_DIR = str(out / "walkers")
    cfg.ENV.WALKERS = [manifest[0]["uid"], manifest[min(1, len(manifest) - 1)]["uid"]]
    from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
    import gym
    entry_point = str(gym.envs.registry.spec("Unimal-eval-v0").entry_point)
    if "metamorph" not in entry_point:
        raise SystemExit("Unimal-eval-v0 is not metamorph's environment: " + entry_point)

    device = torch.device(args.device)
    actor_critic, ob_rms = torch.load(str(snapshot), map_location=device, weights_only=False)
    actor_critic.to(device)
    actor_critic.eval()
    torch.set_num_threads(1)
    in_series = int(cfg.VECENV.IN_SERIES) if cfg.VECENV.TYPE == "SubprocVecEnv" else 1
    types = list(cfg.MODEL.PROPRIOCEPTIVE_OBS_TYPES)
    limbs = int(cfg.MODEL.MAX_LIMBS)
    mask = bg.static_mask(types, limbs)
    static_index, state_index = np.flatnonzero(mask), np.flatnonzero(~mask)

    meta = {"snapshot": str(snapshot), "config": str(config), "steps": args.steps, "batch": args.batch,
            "seed": args.seed, "max_limbs": limbs, "obs_types": types, "token_width": len(mask) // limbs,
            "static_index": static_index.tolist(), "state_index": state_index.tolist(),
            "gamma": float(cfg.PPO.GAMMA), "gae_lambda": float(cfg.PPO.GAE_LAMBDA),
            "log_std": actor_critic.log_std.detach().cpu().reshape(-1).tolist()
            if hasattr(actor_critic, "log_std") else None,
            "ob_rms_mean": np.asarray(ob_rms["proprioceptive"].mean).tolist(),
            "ob_rms_var": np.asarray(ob_rms["proprioceptive"].var).tolist(),
            "clip_obs": 10.0, "dt_note": "reward = forward velocity of the torso (ctrl and stand weights in config)",
            "reward_weights": {"forward": float(cfg.ENV.FORWARD_REWARD_WEIGHT),
                               "ctrl": float(cfg.ENV.CTRL_COST_WEIGHT),
                               "stand": float(cfg.ENV.STAND_REWARD_WEIGHT)}}
    meta_path = out / "meta.json"
    if not meta_path.exists():
        tmp = out / "meta.json.tmp{}".format(args.part)
        tmp.write_text(json.dumps(meta) + "\n")
        os.replace(str(tmp), str(meta_path))

    shards = [manifest[i:i + args.batch] for i in range(0, len(manifest), args.batch)]
    mine = [k for k in range(len(shards)) if k % args.parts == args.part]
    started, done_steps = time.time(), 0
    for done_shards, k in enumerate(mine):
        path = shard_dir / "shard_{:05d}.npz".format(k)
        if path.exists():
            continue
        shard = shards[k]
        ids = [entry["uid"] for entry in shard]
        real = len(ids)
        ids += [ids[0]] * (-len(ids) % in_series)
        seed = args.seed + 1000 * k
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        t0 = time.time()
        env = make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                            sampled_ids=ids, seed=seed)
        try:
            set_ob_rms(env, ob_rms)
            obs = env.reset()
            first = {key: value[:real].detach().cpu().numpy() for key, value in obs.items()}
            prop = first["proprioceptive"].astype(np.float32)
            static = prop[:, static_index]
            dyn, action, mu, reward, done, timeout, value = [prop[:, state_index]], [], [], [], [], [], []
            drift = np.zeros(real)
            other = {key: first[key] for key in first if key != "proprioceptive"}
            for step in range(args.steps):
                with torch.no_grad():
                    v, pi, _, _ = actor_critic(obs, num_samples=len(ids))
                    a = pi.sample()
                value.append(v[:real, 0].float().cpu().numpy())
                action.append(a[:real].float().cpu().numpy())
                mu.append(pi.loc[:real].cpu().numpy().astype(np.float16))
                obs, r, d, infos = env.step(a)
                p = obs["proprioceptive"][:real].detach().cpu().numpy().astype(np.float32)
                dyn.append(p[:, state_index])
                drift = np.maximum(drift, np.abs(p[:, static_index] - static).max(axis=1))
                for key in other:
                    changed = obs[key][:real].detach().cpu().numpy() != other[key]
                    if changed.any():
                        raise SystemExit("observation {} changed during the rollout".format(key))
                reward.append(r[:real, 0].cpu().numpy().astype(np.float32))
                done.append(np.asarray(d[:real], dtype=bool))
                timeout.append(np.array(["timeout" in info for info in infos[:real]], dtype=bool))
            with torch.no_grad():
                v, _, _, _ = actor_critic(obs, num_samples=len(ids))
            value.append(v[:real, 0].float().cpu().numpy())
        finally:
            env.close()
        arrays = dict(uid=np.array([entry["uid"] for entry in shard]), static=static,
                      dyn=np.stack(dyn, 1), action=np.stack(action, 1), mu=np.stack(mu, 1),
                      reward=np.stack(reward, 1), done=np.stack(done, 1), timeout=np.stack(timeout, 1),
                      value=np.stack(value, 1), static_drift=drift.astype(np.float32))
        for key, array in other.items():
            arrays[key] = array
        tmp = shard_dir / "shard_{:05d}.tmp.npz".format(k)
        with open(str(tmp), "wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(str(tmp), str(path))
        done_steps += real * args.steps
        elapsed = time.time() - started
        left = len(mine) - done_shards - 1
        print("[{}] part {} shard {} ({}/{}): {} bodies in {:.0f}s, return mean {:.1f}, drift {:.1e}; "
              "{:.0f} steps/s; about {:.0f} min left".format(
                  time.strftime("%H:%M:%S"), args.part, k, done_shards + 1, len(mine), real, time.time() - t0,
                  float(arrays["reward"].sum(1).mean()), float(drift.max()), done_steps / elapsed,
                  left * elapsed / (done_shards + 1) / 60.0), flush=True)
    print("part {} finished".format(args.part), flush=True)


# ----------------------------------------------------------------------------- summary

def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation) if len(a) > 2 else None


def summary(args):
    out = args.out.resolve(strict=True)
    manifest = {e["uid"]: e for e in read_rows(out / "manifest.jsonl")}
    shards = sorted((out / "shards").glob("shard_?????.npz"))
    got = defaultdict(lambda: defaultdict(list))
    drift, steps, falls = 0.0, 0, 0
    for path in shards:
        data = np.load(str(path))
        window = data["reward"].sum(1)
        drift = max(drift, float(data["static_drift"].max()))
        steps += data["reward"].size
        falls += int((data["done"] & ~data["timeout"]).sum())
        for uid, w in zip(data["uid"], window):
            entry = manifest[str(uid)]
            got[entry["source"]]["window"].append(float(w))
            label = entry.get("label")
            got[entry["source"]]["label"].append(np.nan if label is None else float(label))
    report = {"shards": len(shards), "bodies": sum(len(v["window"]) for v in got.values()),
              "of_bodies": len(manifest), "transitions": steps, "falls": falls, "max_static_drift": drift,
              "by_source": {}}
    for source, v in got.items():
        w, lab = np.array(v["window"]), np.array(v["label"])
        has = ~np.isnan(lab)
        report["by_source"][source] = {
            "bodies": int(len(w)), "window_mean": float(w.mean()), "window_sd": float(w.std()),
            "labelled": int(has.sum()),
            "label_mean": float(lab[has].mean()) if has.any() else None,
            "spearman_vs_label": spearman(w[has], lab[has]) if has.sum() > 2 else None}
    text = json.dumps(report, indent=1)
    (out / "summary.json").write_text(text + "\n")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--base", type=Path, required=True, help="metamorph/output")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", default="critic320_rot_jit", help="critic_plan/policies/NAME")
    p.add_argument("--reference", default="critic40", help="BASE/NAME/labels is the test set")
    p.add_argument("--vae", help="VAE checkpoint (default: the one latent_search/*/config.json names)")
    p.add_argument("--lat-cma", type=int, default=60, help="best CMA-ES bodies (>= 2 replicates) as latent bases")
    p.add_argument("--lat-plan", type=int, default=136, help="random plan bodies as latent bases")
    p.add_argument("--lat-sigmas", type=float, nargs="+", default=[0.15, 0.4],
                   help="neighbourhood radii in units of the reference codes' spread (CMA-ES started at 0.3)")
    p.add_argument("--lat-per-sigma", type=int, default=4)
    p.add_argument("--lat-tries", type=int, default=3, help="decodes drawn per wanted body")
    p.add_argument("--no-repair", dest="repair", action="store_false", help="(the CMA-ES runs repaired near-twins)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=0, help="at most this many bodies per source (testing)")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("collect")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshot")
    p.add_argument("--config")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("summary")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"prepare": prepare, "collect": collect, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()

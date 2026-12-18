#!/usr/bin/env python3
"""Does a critic's gradient with respect to a body's attributes point to better bodies?

A body's continuous design is a vector of scale factors, one per (kind, key) that
metamorph.utils.attribute_jitter.scale_attributes asks for: limb length, limb and torso
density, joint range and motor gear, with mirrored limbs sharing a factor (factor 1 is the
body as it is; the jitter used in training draws factors in [1 - J, 1 + J]).

probe   For one body and one policy snapshot:
        1. state bank: roll the policy out on the body and keep a sample of its observations;
        2. value of a design f: the critic's mean value over the bank, with the observation
           entries that the body's model fixes (masses, shapes, joint frames, ranges, axes,
           gears, ...) replaced by those of the body built with f, read from a fresh environment
           (no simulation steps). The state entries stay as they are, as in Shape Your Body's
           fixed state bank;
        3. gradient of that value by central differences in f (each factor moved by +-h);
        4. bodies along the gradient, against it and along random directions, at equal RMS
           step sizes, rolled out with the same policy (critic_eval.py rollout).
summary Tables of predicted value and realised return by direction and step size.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _location in (ROOT / "derl", ROOT / "metamorph", ROOT):
    if str(_location) not in sys.path:
        sys.path.insert(0, str(_location))

# Per-limb and per-joint observation blocks (metamorph/envs/modules/agent.py) and their widths.
LIMB_WIDTHS = {"body_xpos": 3, "body_xvelp": 3, "body_xvelr": 3, "body_xquat": 4, "body_pos": 3,
               "body_ipos": 3, "body_iquat": 4, "geom_quat": 4, "body_mass": 1, "body_shape": 2,
               "body_friction": 1}
JOINT_WIDTHS = {"qpos": 1, "qvel": 1, "jnt_pos": 3, "joint_axis": 3, "armature": 1, "damping": 1,
                "joint_range": 2, "gear": 1}
# Blocks the model fixes (the rest is state). qpos is normalised by the joint range but is state.
STATIC = {"body_pos", "body_ipos", "body_iquat", "geom_quat", "body_mass", "body_shape", "body_friction",
          "jnt_pos", "joint_axis", "armature", "damping", "joint_range", "gear"}


def static_mask(types, max_limbs):
    """Boolean mask over the flat proprioceptive vector: True where the model fixes the value."""
    limb = [t for t in types if t in LIMB_WIDTHS]
    joint = [t for t in types if t in JOINT_WIDTHS]
    unknown = [t for t in types if t not in LIMB_WIDTHS and t not in JOINT_WIDTHS]
    if unknown:
        raise SystemExit("unknown observation types (width not known here): {}".format(unknown))
    block = []
    for t in limb:
        block += [t in STATIC] * LIMB_WIDTHS[t]
    for _ in range(2):  # two joint slots per limb
        for t in joint:
            block += [t in STATIC] * JOINT_WIDTHS[t]
    return np.array(block * max_limbs, dtype=bool)


def read_body(path):
    """A body file's text without its XML declaration (lxml refuses one in a str)."""
    import re
    return re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", Path(path).read_text())


def design_keys(xml_str):
    """The (kind, key) pairs scale_attributes asks for, in order."""
    from metamorph.utils.attribute_jitter import scale_attributes
    seen = []

    def factor(kind, key):
        if (kind, key) not in seen:
            seen.append((kind, key))
        return 1.0

    scale_attributes(xml_str, factor)
    return seen


def scaled_xml(xml_str, keys, f):
    from metamorph.utils.attribute_jitter import scale_attributes
    index = {k: i for i, k in enumerate(keys)}
    return scale_attributes(xml_str, lambda kind, key: float(f[index[(kind, key)]]))


def directions(gradient, n_random, rng):
    """Unit-RMS directions: along the gradient, against it, and random Gaussian ones."""
    unit = lambda v: v / (np.sqrt(np.mean(v ** 2)) + 1e-12)
    out = {"grad": unit(gradient), "neg": -unit(gradient)}
    for r in range(n_random):
        out["rand{}".format(r)] = unit(rng.standard_normal(len(gradient)))
    return out


class Probe:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.walkers = self.out / "walkers"
        for sub in ("xml", "unimal_init", "tmp_samples"):
            (self.walkers / sub).mkdir(parents=True, exist_ok=True)
        if not (self.walkers / "tmp_samples" / "xml").exists():
            os.symlink("../xml", str(self.walkers / "tmp_samples" / "xml"))
        src = args.walker_dir.resolve(strict=True)
        self.raw = read_body(src / "xml" / (args.name + ".xml"))
        self.pkl = src / "unimal_init" / (args.name + ".pkl")
        self.snapshot, self.config = args.snapshot.resolve(strict=True), args.config.resolve(strict=True)
        os.chdir(str(ROOT / "metamorph"))

        import random
        import torch
        from metamorph.config import cfg
        cfg.merge_from_file(str(self.config))
        cfg.CRITIC.ATTRIBUTE_JITTER = 0.0
        cfg.OUT_DIR = str(self.out)
        cfg.DEVICE = args.device
        cfg.ENV.WALKER_DIR = str(self.walkers)
        if cfg.MIRROR_DATA_AUG:
            raise SystemExit("MIRROR_DATA_AUG reorders limbs; not handled")
        self.cfg, self.torch = cfg, torch
        self.keys = design_keys(self.raw)
        self.base = self.write("base", np.ones(len(self.keys)))
        cfg.ENV.WALKERS = [self.base, self.base]
        from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
        self.make_vec_envs, self.set_ob_rms = make_vec_envs, set_ob_rms
        self.device = torch.device(args.device)
        self.ac, self.ob_rms = torch.load(str(self.snapshot), map_location=self.device, weights_only=False)
        self.ac.to(self.device)
        self.ac.eval()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.set_num_threads(1)
        self.in_series = int(cfg.VECENV.IN_SERIES) if cfg.VECENV.TYPE == "SubprocVecEnv" else 1
        self.mask = static_mask(list(cfg.MODEL.PROPRIOCEPTIVE_OBS_TYPES), int(cfg.MODEL.MAX_LIMBS))

    def write(self, tag, f):
        name = "{}__{}".format(self.args.name, tag)
        (self.walkers / "xml" / (name + ".xml")).write_text(scaled_xml(self.raw, self.keys, f))
        link = self.walkers / "unimal_init" / (name + ".pkl")
        if self.pkl.exists() and not link.exists():
            os.symlink(str(self.pkl), str(link))
        return name

    def env(self, names, seed):
        ids = list(names) + [names[0]] * (-len(names) % self.in_series)
        env = self.make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                 sampled_ids=ids, seed=seed)
        self.set_ob_rms(env, self.ob_rms)
        return env

    def state_bank(self):
        """Observations of the policy's own rollouts on the body (normalised, as the critic sees them)."""
        torch = self.torch
        env = self.env([self.base] * self.args.bank_envs, self.args.seed)
        kept = defaultdict(list)
        try:
            obs = env.reset()
            for _ in range(self.args.steps):
                for k, v in obs.items():
                    kept[k].append(v.detach().cpu())
                with torch.no_grad():
                    _, pi, _, _ = self.ac(obs, num_samples=len(obs["proprioceptive"]))
                obs, _, _, _ = env.step(pi.sample())
        finally:
            env.close()
        bank = {k: torch.cat(v) for k, v in kept.items()}
        rng = np.random.default_rng(self.args.seed)
        pick = rng.choice(len(bank["proprioceptive"]), size=min(self.args.bank_size, len(bank["proprioceptive"])),
                          replace=False)
        bank = {k: v[pick] for k, v in bank.items()}
        real = ~bank["obs_padding_mask"][0].bool().numpy()
        cols = self.mask.reshape(len(real), -1)[real].reshape(-1)
        per_limb = bank["proprioceptive"].numpy().reshape(len(pick), len(real), -1)[:, real].reshape(len(pick), -1)
        spread = np.abs(per_limb[:, cols] - per_limb[:1, cols]).max()
        if spread > 1e-4:
            raise SystemExit("entries taken as fixed by the model change during the rollout (max {})".format(spread))
        return bank

    def static_rows(self, names, chunk=40):
        """Fixed-by-model entries of each body's normalised observation, and its padding mask."""
        rows, masks = [], []
        for start in range(0, len(names), chunk):
            part = names[start:start + chunk]
            env = self.env(part, self.args.seed + 7)
            try:
                obs = env.reset()
                rows.append(obs["proprioceptive"][:len(part)].cpu().numpy()[:, self.mask])
                masks.append(obs["obs_padding_mask"][:len(part)].cpu().numpy().astype(bool))
            finally:
                env.close()
        return np.concatenate(rows), np.concatenate(masks)

    def values(self, bank, rows):
        """Critic's mean value over the bank for each row of fixed entries; also the spread over critic calls."""
        torch = self.torch
        sidx = torch.from_numpy(np.flatnonzero(self.mask))
        out = []
        with torch.no_grad():
            dev = {k: v.to(self.device) for k, v in bank.items()}
            for row in rows:
                p = dev["proprioceptive"].clone()
                p[:, sidx.to(self.device)] = torch.as_tensor(row, dtype=p.dtype, device=self.device)
                obs = dict(dev, proprioceptive=p)
                val, _, _, _ = self.ac(obs, num_samples=len(p))
                out.append(float(val.mean()))
        return np.array(out)

    def run(self):
        args, n = self.args, len(self.keys)
        report = {"name": args.name, "snapshot": str(self.snapshot), "keys": [[k, str(key)] for k, key in self.keys],
                  "n_params": n, "fd_step": args.fd, "bank_size": args.bank_size}
        print("{}: {} design factors".format(args.name, n), flush=True)
        bank = self.state_bank()
        names = [self.base]
        for i in range(n):
            for sign in (+1, -1):
                f = np.ones(n)
                f[i] += sign * args.fd
                names.append(self.write("fd{}{}".format(i, "p" if sign > 0 else "m"), f))
        rows, masks = self.static_rows(names)
        if not (masks == masks[0]).all():
            raise SystemExit("a scaled body has a different limb layout")
        # The base body's fixed entries, read from a fresh environment, must be those of the bank.
        mismatch = float(np.abs(rows[0] - bank["proprioceptive"][0].numpy()[self.mask]).max())
        report["base_static_mismatch"] = mismatch
        if mismatch > 1e-4:
            raise SystemExit("fixed entries of the base body differ from the bank's by {}".format(mismatch))
        v = self.values(bank, rows)
        v_base, plus, minus = v[0], v[1::2], v[2::2]
        gradient = (plus - minus) / (2 * args.fd)
        report.update(value_base=v_base, gradient=gradient.tolist(),
                      curvature=((plus + minus - 2 * v_base) / args.fd ** 2).tolist())
        print("value {:.4f}; gradient RMS {:.4f}, largest {}".format(
            v_base, np.sqrt(np.mean(gradient ** 2)),
            [(self.keys[i][0], round(float(gradient[i]), 4)) for i in np.argsort(-np.abs(gradient))[:5]]), flush=True)
        rng = np.random.default_rng(args.seed + 1)
        dirs = directions(gradient, args.random_dirs, rng)
        candidates = [{"name": self.base, "direction": "base", "step": 0.0}]
        for tag, d in dirs.items():
            for s in args.step_sizes:
                f = np.clip(1.0 + s * d, 1.0 - args.max_change, 1.0 + args.max_change)
                candidates.append({"name": self.write("{}_{:g}".format(tag, s), f), "direction": tag, "step": s,
                                   "rms_change": float(np.sqrt(np.mean((f - 1) ** 2))),
                                   "max_change": float(np.abs(f - 1).max()),
                                   "linear_prediction": float(v_base + gradient @ (f - 1))})
        rows, _ = self.static_rows([c["name"] for c in candidates])
        for c, value in zip(candidates, self.values(bank, rows)):
            c["predicted_value"] = float(value)
        report["candidates"] = candidates
        (self.out / "probe.json").write_text(json.dumps(report, indent=1) + "\n")
        selection = {"bodies": [{"name": c["name"], "role": "probe", "cluster": -1} for c in candidates]}
        (self.out / "selection.json").write_text(json.dumps(selection) + "\n")
        if args.replicates > 0:
            command = [sys.executable, str(ROOT / "reproduction" / "critic_eval.py"), "rollout",
                       "--snapshot", str(self.snapshot), "--config", str(self.config),
                       "--selection", str(self.out / "selection.json"), "--walker-dir", str(self.walkers),
                       "--out", str(self.out / "rows.jsonl"), "--replicates", str(args.replicates),
                       "--batch-envs", str(args.batch_envs), "--device", args.device, "--seed", str(args.seed)]
            subprocess.run(command, check=True)
            summarize(self.out)


def summarize(out):
    out = Path(out)
    report = json.loads((out / "probe.json").read_text())
    returns = defaultdict(list)
    for line in (out / "rows.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            returns[row["name"]].append(row["window_reward_sum"])
    base = report["candidates"][0]["name"]
    r0, v0 = np.mean(returns[base]), report["value_base"]
    table = defaultdict(dict)
    for c in report["candidates"][1:]:
        r = np.array(returns[c["name"]])
        table[c["direction"]][c["step"]] = {"return": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r))),
                                            "gain": float(r.mean() - r0), "predicted_gain": c["predicted_value"] - v0,
                                            "rms_change": c["rms_change"]}
    steps = sorted({c["step"] for c in report["candidates"][1:]})
    randoms = [d for d in table if d.startswith("rand")]
    summary = {"name": report["name"], "base_return": float(r0),
               "base_se": float(np.std(returns[base], ddof=1) / np.sqrt(len(returns[base]))),
               "base_value": v0, "by_step": {}}
    for s in steps:
        rand = np.array([table[d][s]["gain"] for d in randoms])
        rand_se = np.array([table[d][s]["se"] for d in randoms])
        summary["by_step"][s] = {
            "grad_gain": table["grad"][s]["gain"], "grad_se": table["grad"][s]["se"],
            "neg_gain": table["neg"][s]["gain"], "random_gain_mean": float(rand.mean()),
            "random_gain_sd": float(rand.std(ddof=1)) if len(rand) > 1 else None,
            "random_se_mean": float(rand_se.mean()),
            "grad_predicted": table["grad"][s]["predicted_gain"], "neg_predicted": table["neg"][s]["predicted_gain"],
            "random_predicted_mean": float(np.mean([table[d][s]["predicted_gain"] for d in randoms]))}
    summary["table"] = table
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("{}  base return {:.1f} (se {:.1f})".format(report["name"], r0, summary["base_se"]))
    print("  step   grad gain (se)    neg gain   random mean (sd)   | predicted: grad  neg  random")
    for s, e in summary["by_step"].items():
        print("  {:<5}  {:+7.1f} ({:4.1f})   {:+7.1f}   {:+7.1f} ({})   | {:+.3f} {:+.3f} {:+.3f}".format(
            s, e["grad_gain"], e["grad_se"], e["neg_gain"], e["random_gain_mean"],
            "-" if e["random_gain_sd"] is None else "{:.1f}".format(e["random_gain_sd"]),
            e["grad_predicted"], e["neg_predicted"], e["random_predicted_mean"]))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("probe")
    run.add_argument("--snapshot", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--walker-dir", required=True, type=Path, help="holds xml/NAME.xml and unimal_init/NAME.pkl")
    run.add_argument("--name", required=True)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--bank-envs", type=int, default=8)
    run.add_argument("--bank-size", type=int, default=512)
    run.add_argument("--steps", type=int, default=200)
    run.add_argument("--fd", type=float, default=0.02, help="finite-difference step in factor units")
    run.add_argument("--step-sizes", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.15],
                     help="RMS change of the factors along each direction")
    run.add_argument("--max-change", type=float, default=0.4, help="clip every factor to 1 +- this")
    run.add_argument("--random-dirs", type=int, default=4)
    run.add_argument("--replicates", type=int, default=8, help="rollouts per candidate body; 0 = no rollouts")
    run.add_argument("--batch-envs", type=int, default=40)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--seed", type=int, default=0)
    run.set_defaults(function=lambda a: Probe(a).run())
    show = commands.add_parser("summary")
    show.add_argument("--out", required=True, type=Path)
    show.set_defaults(function=lambda a: summarize(a.out))
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

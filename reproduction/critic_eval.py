#!/usr/bin/env python3
"""Does a trained critic rank bodies the way simulation does?

rollout  Every selected body gets its own Unimal-eval-v0 environment (200 steps, as
         in LOKI's candidate evaluation). Records the critic's value at the first
         observation and the reward actually collected.
analyze  Spearman correlation between critic value and realised return, separately
         for training and held-out bodies, next to two references: predicting a
         held-out body by the training body of its cluster, and the agreement
         between two halves of the replicates (the ceiling set by evaluation noise).
compare  Agreement between two runs (e.g. two seeds) on the same bodies.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("window_reward_sum", "loki_fitness")


def spearman(first, second):
    """Spearman rank correlation; None when it is undefined."""
    from scipy.stats import spearmanr
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    keep = np.isfinite(first) & np.isfinite(second)
    if keep.sum() < 3 or np.ptp(first[keep]) == 0 or np.ptp(second[keep]) == 0:
        return None
    return float(spearmanr(first[keep], second[keep]).correlation)


def body_means(rows, field, replicates=None):
    """{name: mean of field over replicates}; rows where the field is missing are skipped."""
    values = defaultdict(list)
    for row in rows:
        if row[field] is not None and (replicates is None or row["replicate"] in replicates):
            values[row["name"]].append(row[field])
    return {name: float(np.mean(items)) for name, items in values.items()}


def top_mean(score, outcome, names, share=0.1):
    """Mean outcome of the bodies with the highest score (the top `share` of names)."""
    if not names:
        return None
    ranked = sorted(names, key=lambda name: score[name], reverse=True)
    return float(np.mean([outcome[name] for name in ranked[:max(1, int(round(len(ranked) * share)))]]))


def summarize(rows, metric):
    roles = {row["name"]: row["role"] for row in rows}
    clusters = {row["name"]: row["cluster"] for row in rows}
    value, outcome = body_means(rows, "value_at_reset"), body_means(rows, metric)
    replicates = sorted({row["replicate"] for row in rows})
    halves = [body_means(rows, metric, set(replicates[offset::2])) for offset in (0, 1)]
    by_cluster = defaultdict(list)
    for name, role in roles.items():
        if role == "train" and name in outcome:
            by_cluster[clusters[name]].append(outcome[name])
    summary = {"metric": metric, "replicates": len(replicates)}
    for role in ("train", "heldout"):
        names = sorted(name for name in roles if roles[name] == role and name in outcome)
        entry = {"bodies": len(names),
                 "critic_vs_simulation": spearman([value[n] for n in names], [outcome[n] for n in names]),
                 "noise_ceiling_split_half": spearman([halves[0].get(n, np.nan) for n in names],
                                                      [halves[1].get(n, np.nan) for n in names]),
                 "mean_return": float(np.mean([outcome[n] for n in names])) if names else None,
                 "top_decile_by_critic": top_mean(value, outcome, names),
                 "top_decile_by_simulation": top_mean(outcome, outcome, names),
                 "sd_return_across_bodies": float(np.std([outcome[n] for n in names])) if names else None}
        if role == "heldout":
            guess = [np.mean(by_cluster[clusters[n]]) if by_cluster[clusters[n]] else np.nan for n in names]
            entry["cluster_training_body_vs_simulation"] = spearman(guess, [outcome[n] for n in names])
        summary[role] = entry
    return summary


def load_rows(path):
    with open(str(path)) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rollout(args):
    selection = json.loads(args.selection.read_text())
    bodies = selection["bodies"]
    names = [body["name"] for body in bodies]
    for location in (ROOT / "derl", ROOT / "metamorph", ROOT):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    config, snapshot = args.config.resolve(strict=True), args.snapshot.resolve(strict=True)
    walker_dir, out = args.walker_dir.resolve(strict=True), args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(str(ROOT / "metamorph"))  # config asset paths are relative to it

    import random
    import torch
    from metamorph.config import cfg
    cfg.merge_from_file(str(config))  # the training run's config.yaml
    if not cfg.LOKI.FINETUNE:
        raise SystemExit("The run was not trained with LOKI.FINETUNE True; environments would differ")
    cfg.CRITIC.ATTRIBUTE_JITTER = 0.0  # bodies are evaluated as they are
    cfg.OUT_DIR = str(out.parent)
    cfg.DEVICE = args.device
    cfg.ENV.WALKER_DIR = str(walker_dir)
    cfg.ENV.WALKERS = names[:2]  # two names: with fewer, make_vec_envs ignores tmp_sample
    from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms  # metamorph before derl
    from metamorph.algos.ppo.model import Agent
    import gym
    entry_point = str(gym.envs.registry.spec("Unimal-eval-v0").entry_point)
    if "metamorph" not in entry_point:
        raise SystemExit("Unimal-eval-v0 is not metamorph's environment: " + entry_point)

    device = torch.device(args.device)
    actor_critic, ob_rms = torch.load(str(snapshot), map_location=device, weights_only=False)
    actor_critic.to(device)
    actor_critic.eval()
    agent = Agent(actor_critic)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    in_series = int(cfg.VECENV.IN_SERIES) if cfg.VECENV.TYPE == "SubprocVecEnv" else 1

    def numpy(tensor):
        return tensor.detach().cpu().numpy().reshape(-1).astype(np.float64)

    kept = {"names": [], "replicate": [], "proprioceptive": [], "obs_padding_mask": []}
    with open(str(out), "w") as stream:
        for start in range(0, len(bodies), args.batch_envs):
            batch = bodies[start:start + args.batch_envs]
            ids = [body["name"] for body in batch]
            ids += [ids[0]] * (-len(ids) % in_series)  # the vec env needs a multiple of in_series
            env = make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                sampled_ids=ids, seed=args.seed + start)
            try:
                set_ob_rms(env, ob_rms)
                for replicate in range(args.replicates):
                    obs = env.reset()
                    if args.save_obs:  # what the critic sees of each body before the first step
                        kept["names"] += [body["name"] for body in batch]
                        kept["replicate"] += [replicate] * len(batch)
                        kept["proprioceptive"].append(obs["proprioceptive"][:len(batch)].cpu().numpy().astype(np.float32))
                        kept["obs_padding_mask"].append(obs["obs_padding_mask"][:len(batch)].cpu().numpy().astype(bool))
                    returns, lengths = [[] for _ in ids], [[] for _ in ids]
                    window = np.zeros(len(ids))
                    for step in range(args.steps):
                        value, action, _ = agent.act(obs, num_samples=len(ids))
                        if step == 0:
                            first_value = numpy(value)
                        obs, reward, _, infos = env.step(action)
                        window += numpy(reward)
                        for index, info in enumerate(infos):
                            if "episode" in info:
                                returns[index].append(float(info["episode"]["r"]))
                                lengths[index].append(int(info["episode"]["l"]))
                    for index, body in enumerate(batch):
                        episodes = returns[index]
                        stream.write(json.dumps({
                            "name": body["name"], "role": body["role"], "cluster": body["cluster"],
                            "base": body.get("base", body["name"]), "replicate": replicate, "value_at_reset": float(first_value[index]),
                            "window_reward_sum": float(window[index]),
                            # LOKI.eval_random_sample: median return of episodes ended in the window
                            "loki_fitness": float(np.median(episodes)) if episodes else None,
                            "episodes": len(episodes),
                            "early_terminations": sum(length < args.steps for length in lengths[index])}) + "\n")
                    stream.flush()
            finally:
                env.close()
            print("evaluated {}/{} bodies".format(min(start + args.batch_envs, len(bodies)), len(bodies)), flush=True)
    if args.save_obs:
        args.save_obs.parent.mkdir(parents=True, exist_ok=True)
        with open(str(args.save_obs), "wb") as stream:
            np.savez_compressed(stream, names=np.array(kept["names"]), replicate=np.array(kept["replicate"]),
                                proprioceptive=np.concatenate(kept["proprioceptive"]),
                                obs_padding_mask=np.concatenate(kept["obs_padding_mask"]))


def analyze(args):
    rows = load_rows(args.rows)
    report = {"rows": str(args.rows), "summaries": [summarize(rows, metric) for metric in METRICS]}
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


def compare(args):
    first, second = load_rows(args.first), load_rows(args.second)
    roles = {row["name"]: row["role"] for row in first}
    report = {}
    for field in ("value_at_reset",) + METRICS:
        a, b = body_means(first, field), body_means(second, field)
        for role in ("train", "heldout"):
            names = sorted(n for n in roles if roles[n] == role and n in a and n in b)
            report["{}_{}".format(field, role)] = spearman([a[n] for n in names], [b[n] for n in names])
    print(json.dumps(report, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("rollout")
    run.add_argument("--snapshot", required=True, type=Path, help="snapshots/iter_NNNNNN.pt")
    run.add_argument("--config", required=True, type=Path, help="config.yaml of the training run")
    run.add_argument("--selection", required=True, type=Path)
    run.add_argument("--walker-dir", required=True, type=Path, help="eval_walkers from critic_bodies.py")
    run.add_argument("--out", required=True, type=Path, help="rows, one JSON line per body and replicate")
    run.add_argument("--replicates", type=int, default=4)
    run.add_argument("--steps", type=int, default=200)
    run.add_argument("--batch-envs", type=int, default=60)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--save-obs", type=Path,
                     help="also write each body's first observation (.npz), the input for critic_fit.py")
    run.set_defaults(function=rollout)
    report = commands.add_parser("analyze")
    report.add_argument("--rows", required=True, type=Path)
    report.add_argument("--out", type=Path)
    report.set_defaults(function=analyze)
    pair = commands.add_parser("compare")
    pair.add_argument("--first", required=True, type=Path)
    pair.add_argument("--second", required=True, type=Path)
    pair.set_defaults(function=compare)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

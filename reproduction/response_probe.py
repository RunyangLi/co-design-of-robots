#!/usr/bin/env python3
"""How much would the frozen policy gain on a body from one natural-gradient step on that body?

The frozen-policy return says what the policy can already do with a body. This probe estimates
the first-order gain of training on it, from the same rollouts that give the return:

    individual response  q(m) = g_m^T (F + damping)^-1 g_m
    population response  p(m) = g_m^T (F + damping)^-1 mean_b g_b      (b: bodies trained together)

  g_m  policy gradient of the action head's last linear layer on body m (GAE advantages)
  F    Fisher matrix of that layer (closed form for a Gaussian head), pooled over bodies or the body's own

A body is rolled out several times; g_m^T F^-1 g_m is estimated from pairs of *different* rollouts
only, so that the noise of one rollout is not counted as signal (after irc/irc_core.py of
RunyangLi/IRC-CoDesign, where the blocks are pieces of one episode).

rollout  Unimal-eval-v0 windows as in critic_eval.py, keeping for every step the score vector of
         the last layer, the reward, the PPO value and the episode ends; plus each body's Fisher.
analyze  Responses per body, their split-half reliability, and (with --after) how well they
         predict the return after a short training, beyond the frozen-policy return itself.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- estimators (numpy only)

def spearman(first, second):
    from scipy.stats import spearmanr
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    keep = np.isfinite(first) & np.isfinite(second)
    if keep.sum() < 4 or np.ptp(first[keep]) == 0 or np.ptp(second[keep]) == 0:
        return None
    return float(spearmanr(first[keep], second[keep]).correlation)


def next_values(value, done, timeout):
    """Value to bootstrap from after each step, and whether the episode goes on.

    value: (N, T+1), the last column is the value after the window. A fall ends the episode with
    nothing to come; the time limit cuts it, and the value of the state before the cut stands in
    for the unseen next state (the environment has already been reset).
    """
    following = value[:, 1:].copy()
    following[timeout] = value[:, :-1][timeout]
    following[done & ~timeout] = 0.0
    return following, ~done


def return_scale(reward, value, done, timeout, gamma):
    """Factor between raw rewards and the value head, which was trained on normalised rewards.

    Least squares for c in  discounted raw reward to the end  =  c * (V_t - discounted bootstrap value).
    """
    following, goes_on = next_values(value, done, timeout)
    steps = reward.shape[1]
    collected, boot = np.zeros_like(reward, dtype=float), np.zeros_like(reward, dtype=float)
    for step in reversed(range(steps)):
        later = step + 1 < steps
        carry = goes_on[:, step] & later
        collected[:, step] = reward[:, step] + gamma * np.where(carry, collected[:, min(step + 1, steps - 1)], 0.0)
        boot[:, step] = np.where(carry, gamma * boot[:, min(step + 1, steps - 1)], gamma * following[:, step])
    span = value[:, :-1] - boot
    return float((collected * span).sum() / max((span * span).sum(), 1e-12))


def advantages(reward, value, done, timeout, gamma, lam, scale, center=True):
    """GAE in the value head's units; (N, T)."""
    following, goes_on = next_values(value, done, timeout)
    delta = reward / scale + gamma * following - value[:, :-1]
    out, running = np.zeros_like(delta, dtype=float), np.zeros(len(delta))
    for step in reversed(range(delta.shape[1])):
        running = delta[:, step] + gamma * lam * goes_on[:, step] * running
        out[:, step] = running
    if center:  # a per-rollout baseline; E[score] = 0, so it only removes variance
        out -= out.mean(axis=1, keepdims=True)
    return out


def rollout_gradients(score, advantage, chunk=64):
    """(N, D): mean over the steps of advantage * score, one gradient per rollout."""
    out = np.zeros((score.shape[0], score.shape[2]))
    for start in range(0, len(out), chunk):
        part = slice(start, start + chunk)
        out[part] = np.einsum("nt,ntd->nd", advantage[part], score[part].astype(np.float64)) / score.shape[1]
    return out


def damped(fisher, damping):
    """fisher: (J, d, d) blocks -> the same with damping * mean eigenvalue on the diagonal."""
    size = fisher.shape[0] * fisher.shape[1]
    ridge = damping * sum(np.trace(block) for block in fisher) / size
    return fisher + ridge * np.eye(fisher.shape[1])[None]


def solve_blocks(fisher, vectors):
    """F^-1 v for block-diagonal F (J, d, d) and vectors (..., J*d)."""
    blocks, width = fisher.shape[0], fisher.shape[1]
    parts = vectors.reshape(-1, blocks, width)
    out = np.stack([np.linalg.solve(fisher[j], parts[:, j].T).T for j in range(blocks)], axis=1)
    return out.reshape(vectors.shape)


def cross_quadratic(gradients, solved):
    """Mean of g_i^T F^-1 g_j over pairs i != j of one body's rollouts; None with fewer than two."""
    count = len(gradients)
    if count < 2:
        return None
    total = float(gradients.sum(0) @ solved.sum(0))
    same = float((gradients * solved).sum())
    return (total - same) / (count * (count - 1))


def responses(names, groups, gradients, fishers, counts, damping=1e-2, own_fisher=False, keep=None):
    """Per body: individual response (cross-rollout and plain) and population response in its group.

    names, groups: (N,) body and group of every rollout; gradients: (N, D);
    fishers: {body: (J, d, d) summed over its steps}; counts: {body: steps}.
    keep: optional boolean (N,) choosing the rollouts to use.
    """
    names, groups = np.asarray(names), np.asarray(groups)
    if keep is None:
        keep = np.ones(len(names), dtype=bool)
    bodies = sorted(set(names[keep]))
    pooled = damped(sum(fishers[b] for b in bodies) / sum(counts[b] for b in bodies), damping)
    means, solved_means, result = {}, {}, {}
    for body in bodies:
        rows = keep & (names == body)
        fisher = damped(fishers[body] / counts[body], damping) if own_fisher else pooled
        solved = solve_blocks(fisher, gradients[rows])
        means[body], solved_means[body] = gradients[rows].mean(0), solved.mean(0)
        result[body] = {"group": str(groups[rows][0]), "rollouts": int(rows.sum()),
                        "individual": cross_quadratic(gradients[rows], solved),
                        "individual_plain": float(means[body] @ solved_means[body])}
    members = defaultdict(list)
    for body in bodies:
        members[result[body]["group"]].append(body)
    for group, inside in members.items():
        total = sum(means[b] for b in inside)
        for body in inside:
            own = result[body]["individual"]
            if own is None:
                result[body]["population"] = None
                continue
            others = float(solved_means[body] @ (total - means[body]))
            result[body]["population"] = (own + others) / len(inside)
    return result


# ---------------------------------------------------------------- rollout

def head_statistics(hidden, action, mean, act_padding_mask, variance):
    """Score vector (B, joints*(d+1)) and Fisher (B, joints, d+1, d+1) of the action head for one step.

    hidden: the head's input (limbs, B, d); action, mean, act_padding_mask: (B, limbs*joints);
    variance: (1, limbs, joints). The last of the d+1 inputs is the bias.
    """
    import torch
    limbs, joints = variance.shape[1], variance.shape[2]
    real = (~act_padding_mask.bool()).reshape(-1, limbs, joints).double()
    hidden = hidden.permute(1, 0, 2).double()
    hidden = torch.cat([hidden, torch.ones_like(hidden[..., :1])], -1)
    weight = (action - mean).reshape(-1, limbs, joints).double() / variance * real
    score = torch.einsum("blj,bld->bjd", weight, hidden)
    fisher = torch.einsum("blj,bld,ble->bjde", real / variance, hidden, hidden)
    return score.reshape(len(score), -1), fisher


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
    cfg.merge_from_file(str(config))
    if not cfg.LOKI.FINETUNE:
        raise SystemExit("The run was not trained with LOKI.FINETUNE True; environments would differ")
    cfg.CRITIC.ATTRIBUTE_JITTER = 0.0
    cfg.OUT_DIR = str(out.parent)
    cfg.DEVICE = args.device
    cfg.ENV.WALKER_DIR = str(walker_dir)
    cfg.ENV.WALKERS = names[:2]
    from metamorph.algos.ppo.envs import make_vec_envs, set_ob_rms
    import gym
    entry_point = str(gym.envs.registry.spec("Unimal-eval-v0").entry_point)
    if "metamorph" not in entry_point:
        raise SystemExit("Unimal-eval-v0 is not metamorph's environment: " + entry_point)

    device = torch.device(args.device)
    actor_critic, ob_rms = torch.load(str(snapshot), map_location=device, weights_only=False)
    actor_critic.to(device)
    actor_critic.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    in_series = int(cfg.VECENV.IN_SERIES) if cfg.VECENV.TYPE == "SubprocVecEnv" else 1

    head = actor_critic.mu_net.decoder[-1]
    joints, limbs = head.out_features, actor_critic.seq_len
    captured = {}
    hook = head.register_forward_hook(lambda module, inputs, output: captured.update(h=inputs[0].detach()))
    variance = torch.exp(2 * actor_critic.log_std.detach()).reshape(1, limbs, joints).double()

    kept = defaultdict(list)
    fishers, counts = {}, defaultdict(int)
    try:
        for start in range(0, len(bodies), args.batch_envs):
            batch = bodies[start:start + args.batch_envs]
            ids = [body["name"] for body in batch]
            real_envs = len(ids)
            ids += [ids[0]] * (-len(ids) % in_series)
            env = make_vec_envs(training=False, norm_rew=False, num_env=len(ids), tmp_sample=True,
                                sampled_ids=ids, seed=args.seed + start)
            try:
                set_ob_rms(env, ob_rms)
                fisher_sum = None
                for replicate in range(args.replicates):
                    obs = env.reset()
                    scores, rewards, values, dones, timeouts = [], [], [], [], []
                    for step in range(args.steps):
                        with torch.no_grad():
                            value, pi, _, _ = actor_critic(obs, num_samples=len(ids))
                            action = pi.sample()
                            score, fisher = head_statistics(captured["h"], action, pi.loc,
                                                            obs["act_padding_mask"], variance)
                        fisher_sum = fisher if fisher_sum is None else fisher_sum + fisher
                        obs, reward, done, infos = env.step(action)
                        scores.append(score[:real_envs].float().cpu().numpy())
                        values.append(value[:real_envs, 0].float().cpu().numpy())
                        rewards.append(reward[:real_envs, 0].cpu().numpy())
                        dones.append(np.asarray(done[:real_envs], dtype=bool))
                        timeouts.append(np.array(["timeout" in info for info in infos[:real_envs]], dtype=bool))
                    with torch.no_grad():
                        value, _, _, _ = actor_critic(obs, num_samples=len(ids))
                    values.append(value[:real_envs, 0].float().cpu().numpy())
                    kept["names"] += [body["name"] for body in batch]
                    kept["replicate"] += [replicate] * real_envs
                    kept["score"].append(np.stack(scores, 1))
                    kept["reward"].append(np.stack(rewards, 1))
                    kept["value"].append(np.stack(values, 1))
                    kept["done"].append(np.stack(dones, 1))
                    kept["timeout"].append(np.stack(timeouts, 1))
                fisher_sum = fisher_sum[:real_envs].cpu().numpy()
                for index, body in enumerate(batch):
                    fishers[body["name"]] = fisher_sum[index]
                    counts[body["name"]] += args.replicates * args.steps
            finally:
                env.close()
            print("probed {}/{} bodies".format(min(start + args.batch_envs, len(bodies)), len(bodies)), flush=True)
    finally:
        hook.remove()
    order = sorted(fishers)
    meta = {"snapshot": str(snapshot), "selection": str(args.selection), "steps": args.steps,
            "replicates": args.replicates, "seed": args.seed, "gamma": float(cfg.PPO.GAMMA),
            "gae_lambda": float(cfg.PPO.GAE_LAMBDA), "joints": joints, "limbs": limbs}
    with open(str(out), "wb") as stream:
        np.savez(stream, names=np.array(kept["names"]), replicate=np.array(kept["replicate"]),
                 score=np.concatenate(kept["score"]).astype(np.float32),
                 reward=np.concatenate(kept["reward"]).astype(np.float32),
                 value=np.concatenate(kept["value"]).astype(np.float32),
                 done=np.concatenate(kept["done"]), timeout=np.concatenate(kept["timeout"]),
                 fisher_names=np.array(order), fisher=np.stack([fishers[name] for name in order]),
                 fisher_steps=np.array([counts[name] for name in order]), meta=json.dumps(meta))


# ---------------------------------------------------------------- analyze

def load_probes(pairs):
    """[(group, path)] -> rollout arrays joined over the files, Fisher per body, meta of the first."""
    parts, fishers, counts, meta = defaultdict(list), {}, {}, None
    for group, path in pairs:
        with np.load(str(path), allow_pickle=False) as data:
            meta = meta or json.loads(str(data["meta"]))
            for key in ("replicate", "score", "reward", "value", "done", "timeout"):
                parts[key].append(data[key])
            # body names repeat between body sets: a body is known by its group and name
            parts["names"].append(np.array(["{}/{}".format(group, name) for name in data["names"]]))
            parts["groups"].append(np.array([group] * len(data["names"])))
            for name, fisher, steps in zip(data["fisher_names"], data["fisher"], data["fisher_steps"]):
                key = "{}/{}".format(group, name)
                if key in fishers:
                    raise SystemExit("body {} appears twice in group {}".format(name, group))
                fishers[key], counts[key] = fisher, int(steps)
    return {key: np.concatenate(value) for key, value in parts.items()}, fishers, counts, meta


def body_table(data, fishers, counts, meta, args):
    scale = args.ret_scale or return_scale(data["reward"], data["value"], data["done"], data["timeout"], meta["gamma"])
    lam = meta["gae_lambda"] if args.gae_lambda is None else args.gae_lambda
    advantage = advantages(data["reward"], data["value"], data["done"], data["timeout"], meta["gamma"], lam, scale,
                           center=not args.no_center)
    gradients = rollout_gradients(data["score"], advantage)
    names, groups, replicate = data["names"], data["groups"], data["replicate"]
    table = responses(names, groups, gradients, fishers, counts, args.damping)
    own = responses(names, groups, gradients, fishers, counts, args.damping, own_fisher=True)
    halves = [responses(names, groups, gradients, fishers, counts, args.damping, keep=replicate % 2 == h)
              for h in (0, 1)]
    fewer = {k: responses(names, groups, gradients, fishers, counts, args.damping, keep=replicate < k)
             for k in (2, 4) if k < replicate.max() + 1}
    window = data["reward"].sum(1)
    for body, row in table.items():
        rows = names == body
        row["zero_shot"] = float(window[rows].mean())
        row["zero_shot_sd"] = float(window[rows].std(ddof=1)) if rows.sum() > 1 else None
        row["positive_advantage"] = float(np.maximum(advantage[rows], 0).mean())
        row["falls"] = float((data["done"][rows] & ~data["timeout"][rows]).sum(1).mean())
        row["individual_own_fisher"] = own[body]["individual"]
        for h in (0, 1):
            row["individual_half{}".format(h)] = halves[h][body]["individual"] if body in halves[h] else None
            row["population_half{}".format(h)] = halves[h][body]["population"] if body in halves[h] else None
        for k, part in fewer.items():
            row["individual_first{}".format(k)] = part[body]["individual"]
            row["population_first{}".format(k)] = part[body]["population"]
    return table, scale, lam


def partial_spearman(x, y, control):
    """Rank correlation of x and y after removing what the control explains in both (ranks, linear)."""
    from scipy.stats import rankdata
    x, y, control = (rankdata(np.asarray(v, dtype=float)) for v in (x, y, control))
    design = np.column_stack([np.ones(len(control)), control])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def within_groups(values, groups):
    """Subtract each group's mean (groups were trained separately)."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    out = values.copy()
    for group in set(groups):
        out[groups == group] -= values[groups == group].mean()
    return out


def interval(function, size, draws=2000, seed=0):
    """Bootstrap 95 % interval over bodies of function(index array)."""
    rng = np.random.default_rng(seed)
    found = [function(rng.integers(0, size, size)) for _ in range(draws)]
    found = [value for value in found if value is not None]
    return [float(np.percentile(found, 2.5)), float(np.percentile(found, 97.5))] if found else None


def cross_validated_r2(features, target, groups, folds=5, seed=0):
    """Out-of-fold R^2 of a linear fit; folds are the groups when there are at least three."""
    features, target, groups = np.asarray(features, dtype=float), np.asarray(target, dtype=float), np.asarray(groups)
    labels = sorted(set(groups))
    if len(labels) >= 3:
        fold = np.array([labels.index(g) for g in groups])
    else:
        fold = np.random.default_rng(seed).permutation(len(target)) % folds
    predicted = np.zeros(len(target))
    for k in set(fold):
        train, test = fold != k, fold == k
        design = np.column_stack([np.ones(train.sum()), features[train]])
        weights = np.linalg.lstsq(design, target[train], rcond=None)[0]
        predicted[test] = np.column_stack([np.ones(test.sum()), features[test]]) @ weights
    return float(1 - ((target - predicted) ** 2).sum() / ((target - target.mean()) ** 2).sum())


def analyze(args):
    from scipy.stats import rankdata
    data, fishers, counts, meta = load_probes(args.probe)
    table, scale, lam = body_table(data, fishers, counts, meta, args)
    bodies = sorted(table)
    column = lambda key: np.array([np.nan if table[b].get(key) is None else table[b][key] for b in bodies])
    report = {"bodies": len(bodies), "rollouts_per_body": int(np.median([table[b]["rollouts"] for b in bodies])),
              "return_scale": scale, "gae_lambda": lam, "damping": args.damping,
              "share_negative_individual": float((column("individual") < 0).mean()),
              "reliability_split_half": {
                  "individual": spearman(column("individual_half0"), column("individual_half1")),
                  "population": spearman(column("population_half0"), column("population_half1"))},
              "zero_shot_vs": {key: spearman(column("zero_shot"), column(key))
                               for key in ("individual", "population", "positive_advantage")},
              "individual_pooled_vs_own_fisher": spearman(column("individual"), column("individual_own_fisher"))}
    if args.after:
        after = defaultdict(list)
        for group, path in args.after:
            with open(str(path)) as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        after["{}/{}".format(group, row["name"])].append(row["window_reward_sum"])
        for body in bodies:
            table[body]["after"] = float(np.mean(after[body])) if body in after else None
        have = np.array([table[b]["after"] is not None for b in bodies])
        groups = np.array([table[b]["group"] for b in bodies])[have]
        zero, trained = column("zero_shot")[have], column("after")[have]
        zero_w, trained_w = within_groups(zero, groups), within_groups(trained, groups)
        gain_w = trained_w - zero_w
        result = {"bodies": int(have.sum()), "groups": sorted(set(groups)),
                  "zero_shot_vs_after": spearman(zero, trained),
                  "zero_shot_vs_after_within_groups": spearman(zero_w, trained_w),
                  "r2_after_from_zero_shot": cross_validated_r2(rankdata(zero_w)[:, None], trained_w, groups),
                  "predictors": {}}
        keys = ["individual", "population", "individual_plain", "individual_own_fisher", "positive_advantage"]
        keys += [key for key in ("individual_first2", "population_first2", "individual_first4", "population_first4")
                 if key in table[bodies[0]]]
        for key in keys:
            x = within_groups(column(key)[have], groups)
            both = np.column_stack([rankdata(zero_w), rankdata(x)])
            result["predictors"][key] = {
                "vs_gain": spearman(x, gain_w), "vs_after": spearman(x, trained_w),
                "vs_after_given_zero_shot": partial_spearman(x, trained_w, zero_w),
                "vs_after_given_zero_shot_interval": interval(
                    lambda pick: partial_spearman(x[pick], trained_w[pick], zero_w[pick]), len(x)),
                "r2_after_from_zero_shot_and_this": cross_validated_r2(both, trained_w, groups)}
        report["after_training"] = result
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        with open(str(args.out.with_suffix(".bodies.jsonl")), "w") as stream:
            for body in bodies:
                stream.write(json.dumps(dict(name=body, **table[body])) + "\n")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("rollout")
    run.add_argument("--snapshot", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path, help="config.yaml of the training run")
    run.add_argument("--selection", required=True, type=Path)
    run.add_argument("--walker-dir", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path, help=".npz with the per-step statistics")
    run.add_argument("--replicates", type=int, default=8)
    run.add_argument("--steps", type=int, default=200)
    run.add_argument("--batch-envs", type=int, default=60)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--seed", type=int, default=0)
    run.set_defaults(function=rollout)
    report = commands.add_parser("analyze")
    report.add_argument("--probe", required=True, nargs=2, action="append", metavar=("GROUP", "NPZ"),
                        help="bodies that were (or would be) trained together, and their rollout file")
    report.add_argument("--after", nargs=2, action="append", metavar=("GROUP", "JSONL"),
                        help="rows of critic_eval.py for the group's bodies after its training")
    report.add_argument("--damping", type=float, default=1e-2, help="relative to the Fisher's mean eigenvalue")
    report.add_argument("--gae-lambda", type=float, help="default: the training run's")
    report.add_argument("--ret-scale", type=float, help="raw reward per unit of the value head; default: fitted")
    report.add_argument("--no-center", action="store_true", help="keep each rollout's mean advantage")
    report.add_argument("--out", type=Path)
    report.set_defaults(function=analyze)
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

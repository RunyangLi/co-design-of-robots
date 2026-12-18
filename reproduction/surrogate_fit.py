#!/usr/bin/env python3
"""Can a body's return under a fixed policy be predicted from its latent z?

Input: bodies chosen by critic_bodies.py and their simulated returns from
`critic_eval.py rollout` (one rows file per labelling policy). For each rows file
and each return metric, several predictors of return from z are cross-validated:

  random   5 folds over bodies: test bodies come from clusters seen in training
  cluster  5 folds over whole clusters: test bodies come from unseen clusters

and compared with the PPO critic's own value at reset, which uses no labels.
Reported: Spearman correlation of out-of-fold predictions with simulated return,
and what picking the predicted top 10% of bodies would have earned.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS = ("window_reward_sum", "loki_fitness")


def models():
    return {
        "knn5": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")),
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))),
        "boosting": lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, early_stopping=True, validation_fraction=0.15, random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(256, 256), alpha=1e-3, early_stopping=True, max_iter=500, random_state=0)),
    }


def rho(first, second):
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if len(first) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(spearmanr(first, second).correlation)


def cluster_mean_predictions(train_clusters, train_y, test_clusters):
    means = {c: train_y[train_clusters == c].mean() for c in np.unique(train_clusters)}
    return np.array([means.get(c, train_y.mean()) for c in test_clusters])


def top_decile(prediction, y):
    """Mean simulated return of the bodies ranked in the top 10% by a prediction."""
    count = max(1, len(y) // 10)
    return float(y[np.argsort(-prediction)[:count]].mean())


def cross_validate(z, y, clusters, scheme, seed):
    """Out-of-fold predictions per model for one split scheme."""
    if scheme == "random":
        folds = KFold(n_splits=min(5, len(y)), shuffle=True, random_state=seed).split(z)
    else:
        folds = GroupKFold(n_splits=min(5, len(np.unique(clusters)))).split(z, y, clusters)
    predictions = defaultdict(lambda: np.full(len(y), np.nan))
    per_fold = defaultdict(list)
    for train, test in folds:
        mean, scale = y[train].mean(), y[train].std() + 1e-12
        fold = {"cluster_mean": cluster_mean_predictions(clusters[train], y[train], clusters[test])}
        for name, make in models().items():
            fold[name] = make().fit(z[train], (y[train] - mean) / scale).predict(z[test]) * scale + mean
        for name, values in fold.items():
            predictions[name][test] = values
            per_fold[name].append(rho(values, y[test]))
    return predictions, per_fold


def evaluate(z, y, clusters, critic_value, seed):
    report = {"bodies": int(len(y)), "mean_return": float(y.mean()), "sd_return": float(y.std()),
              "top_decile_oracle": top_decile(y, y),
              "ppo_critic": {"spearman": rho(critic_value, y), "top_decile_return": top_decile(critic_value, y)}}
    for scheme in ("random", "cluster"):
        predictions, per_fold = cross_validate(z, y, clusters, scheme, seed)
        report[scheme] = {}
        for name, values in predictions.items():
            folds = [value for value in per_fold[name] if value is not None]
            report[scheme][name] = {"spearman_pooled": rho(values, y),
                                    "spearman_fold_mean": float(np.mean(folds)) if folds else None,
                                    "spearman_fold_min": float(np.min(folds)) if folds else None,
                                    "top_decile_return": top_decile(values, y)}
    return report


def load_labels(path):
    """Per body: mean of each metric and of the critic value, plus the first two replicates."""
    rows = [json.loads(line) for line in open(str(path)) if line.strip()]
    table = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for field in METRICS + ("value_at_reset",):
            if row[field] is not None:
                table[row["name"]][field].append((row["replicate"], row[field]))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--rows", required=True, type=Path, action="append",
                        help="rows from critic_eval.py rollout; repeat for several labelling policies")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    selection = json.loads(args.selection.read_text())
    clustering = Path(selection["clustering"])
    keys = {key: row for row, key in enumerate(json.loads((clustering / "keys.json").read_text()))}
    latents = np.load(str(clustering / "latents.npy"), mmap_mode="r")
    bodies = {body["name"]: body for body in selection["bodies"]}
    report = {"selection": str(args.selection), "runs": {}}
    means = {}
    for path in args.rows:
        table = load_labels(path)
        run = {}
        for metric in METRICS:
            names = sorted(name for name in table if table[name][metric] and name in bodies)
            z = np.stack([np.asarray(latents[keys[bodies[name]["key"]]], dtype=np.float32).reshape(-1) for name in names])
            y = np.array([np.mean([value for _, value in table[name][metric]]) for name in names])
            clusters = np.array([bodies[name]["cluster"] for name in names])
            critic = np.array([np.mean([value for _, value in table[name]["value_at_reset"]]) for name in names])
            run[metric] = evaluate(z, y, clusters, critic, args.seed)
            halves = [[dict(table[name][metric]).get(replicate, np.nan) for name in names] for replicate in (0, 1)]
            keep = np.isfinite(halves[0]) & np.isfinite(halves[1])
            run[metric]["replicate_0_vs_1"] = rho(np.array(halves[0])[keep], np.array(halves[1])[keep])
            means[(str(path), metric)] = dict(zip(names, y))
        report["runs"][str(path)] = run
    if len(args.rows) >= 2:
        first, second = str(args.rows[0]), str(args.rows[1])
        report["between_first_two_runs"] = {}
        for metric in METRICS:
            shared = sorted(set(means[(first, metric)]) & set(means[(second, metric)]))
            report["between_first_two_runs"][metric] = rho([means[(first, metric)][n] for n in shared],
                                                           [means[(second, metric)][n] for n in shared])
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    for path, run in report["runs"].items():
        for metric, entry in run.items():
            print("\n{} | {} | {} bodies | mean {:.1f} sd {:.1f} | replicate 0 vs 1: {}".format(
                path, metric, entry["bodies"], entry["mean_return"], entry["sd_return"], entry["replicate_0_vs_1"]))
            print("  top-10% return: oracle {:.1f}, average body {:.1f}".format(entry["top_decile_oracle"], entry["mean_return"]))
            print("  {:<22}{:>10}{:>12}".format("PPO critic (no labels)", _fmt(entry["ppo_critic"]["spearman"]),
                                              _fmt(entry["ppo_critic"]["top_decile_return"], 1)))
            for scheme in ("random", "cluster"):
                print("  split = {}: model, Spearman (pooled), top-10% return".format(scheme))
                for name, result in entry[scheme].items():
                    print("    {:<20}{:>10}{:>12}".format(name, _fmt(result["spearman_pooled"]),
                                                          _fmt(result["top_decile_return"], 1)))
    if "between_first_two_runs" in report:
        print("\nreturn agreement between the first two runs:", report["between_first_two_runs"])


def _fmt(value, digits=3):
    return "n/a" if value is None else "{:.{}f}".format(value, digits)


if __name__ == "__main__":
    main()

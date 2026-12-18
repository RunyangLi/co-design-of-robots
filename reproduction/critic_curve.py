#!/usr/bin/env python3
"""How well does the critic rank unseen bodies at each checkpoint of a run?

Reads the rows that critic_eval.py rollout wrote for several checkpoints of one or
more runs (RUN/common_test/rows_iter_NNNNNN.jsonl) and prints, per checkpoint, the
rank correlation between critic value and realised return, and the mean return of
the tenth of the bodies the critic ranks highest.

The checkpoint to stop at is chosen on one half of the test bodies (validation) and
reported on the other half, so the reported number is not picked on the bodies it
is measured on.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from critic_eval import body_means, load_rows, spearman, top_mean


def checkpoints(run):
    """{iteration: rows file}; a file named rows_final_iter_N counts as iteration N."""
    found = {}
    for path in sorted((run / "common_test").glob("rows_*iter_*.jsonl")):
        match = re.fullmatch(r"rows_(?:final_)?iter_(\d+)\.jsonl", path.name)
        if match and path.stat().st_size:
            found[int(match.group(1))] = path
    return found


def describe(path, metric):
    rows = load_rows(path)
    value, outcome = body_means(rows, "value_at_reset"), body_means(rows, metric)
    names = sorted(name for name in value if name in outcome)
    halves = {"validation": names[0::2], "test": names[1::2]}  # alternate bodies, so every cluster is in both
    entry = {"bodies": len(names),
             "rank_correlation": spearman([value[n] for n in names], [outcome[n] for n in names]),
             "mean_return": float(np.mean([outcome[n] for n in names])),
             "top_decile_by_critic": top_mean(value, outcome, names),
             "top_decile_by_simulation": top_mean(outcome, outcome, names)}
    for half, chosen in halves.items():
        entry[half] = {"rank_correlation": spearman([value[n] for n in chosen], [outcome[n] for n in chosen]),
                       "mean_return": float(np.mean([outcome[n] for n in chosen])),
                       "top_decile_by_critic": top_mean(value, outcome, chosen)}
    return entry


def number(value, digits=3):
    return "   n/a" if value is None else "{:6.{}f}".format(value, digits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                        help="a run directory with common_test/; repeatable")
    parser.add_argument("--metric", default="window_reward_sum", choices=("window_reward_sum", "loki_fitness"))
    parser.add_argument("--out", type=Path, help="write the numbers as JSON")
    args = parser.parse_args(argv)

    report = {"metric": args.metric, "runs": {}}
    for item in args.run:
        name, _, folder = item.partition("=")
        table = {iteration: describe(path, args.metric) for iteration, path in checkpoints(Path(folder)).items()}
        if not table:
            print("\n{}: no scored checkpoints in {}".format(name, folder))
            continue
        print("\n{}  ({})".format(name, folder))
        print("  iter   rank corr  (validation / test half)   mean return   top 10% by critic   top 10% by simulation")
        for iteration in sorted(table):
            row = table[iteration]
            print("  {:4d}   {}     ({} / {})          {}        {}             {}".format(
                iteration, number(row["rank_correlation"]), number(row["validation"]["rank_correlation"]),
                number(row["test"]["rank_correlation"]), number(row["mean_return"], 1),
                number(row["top_decile_by_critic"], 1), number(row["top_decile_by_simulation"], 1)))
        scored = [i for i in table if table[i]["validation"]["rank_correlation"] is not None]
        chosen = max(scored, key=lambda i: table[i]["validation"]["rank_correlation"]) if scored else None
        if chosen is not None:
            test = table[chosen]["test"]
            print("  stop at iteration {} (best on the validation half): test half rank corr {}, "
                  "top 10% by critic {} vs average {}".format(
                      chosen, number(test["rank_correlation"]).strip(),
                      number(test["top_decile_by_critic"], 1).strip(), number(test["mean_return"], 1).strip()))
        report["runs"][name] = {"directory": str(folder), "chosen_iteration": chosen,
                                "checkpoints": {str(i): table[i] for i in sorted(table)}}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

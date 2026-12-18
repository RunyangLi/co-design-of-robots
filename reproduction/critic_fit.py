#!/usr/bin/env python3
"""Fit the critic of a frozen policy on bodies the policy never trained on.

PPO trains its critic only on the bodies the policy is trained on, a few hundred.
Here the policy is frozen and has been rolled out on thousands of other bodies
(critic_eval.py rollout --save-obs): for each body we know its first observation
and the return the policy then collected. The value network of the policy
snapshot is trained on these pairs and tested on bodies it has not seen.

Reported for the test bodies: rank correlation between prediction and return, and
the mean return of the tenth of the bodies ranked highest, for
  the critic before fitting (PPO's own, or --init-critic),
  the critic fitted on increasing numbers of bodies (--sizes),
  an ensemble fitted on everything (--ensemble), and one fitted from random weights,
  references that never see the body's observation: the mean of its cluster, and
  regressions on its latent code z (--clustering).
With --target the returns to predict come from other rollouts of the same bodies,
e.g. after the policy has been trained on them for a while.
"""
import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from critic_eval import body_means, load_rows, spearman, top_mean

ROOT = Path(__file__).resolve().parents[1]


class Rollouts:
    """First observations and returns of a set of bodies (one or more rollout files)."""

    def __init__(self, pairs, metric, targets=None):
        self.bodies, props, masks, offset = {}, [], [], 0
        for rows_path, obs_path in pairs:
            data = np.load(str(obs_path))
            where = {(str(name), int(replicate)): offset + index
                     for index, (name, replicate) in enumerate(zip(data["names"], data["replicate"]))}
            for row in load_rows(rows_path):
                entry = self.bodies.setdefault(row["name"], {
                    "cluster": row["cluster"], "base": row.get("base", row["name"]),
                    "obs": [], "returns": [], "replicates": [], "ppo": []})
                entry["obs"].append(where[(row["name"], row["replicate"])])
                entry["returns"].append(row[metric])
                entry["replicates"].append(row["replicate"])
                entry["ppo"].append(row["value_at_reset"])
            props.append(data["proprioceptive"])
            masks.append(data["obs_padding_mask"])
            offset += len(data["names"])
        self.prop, self.mask = np.concatenate(props), np.concatenate(masks)
        for entry in self.bodies.values():
            entry["own_return"] = float(np.mean(entry["returns"]))
            entry["target"] = entry["own_return"]
        if targets is not None:  # predict these returns instead; bodies without one are left out
            self.bodies = {name: dict(entry, target=targets[name])
                           for name, entry in self.bodies.items() if name in targets}

    def names(self):
        return sorted(self.bodies)

    def target(self, names):
        return np.array([self.bodies[name]["target"] for name in names])


def value(net, seq_len, prop, mask):
    """ActorCritic.forward's value: mean of the per-limb outputs over the real limbs."""
    tokens = prop.reshape(prop.shape[0], seq_len, -1).permute(1, 0, 2)
    limbs, _ = net(tokens, mask, {}, None)
    limbs = limbs * (~mask)
    return limbs.sum(dim=1) / (seq_len - mask.sum(dim=1))


def predict(torch, net, seq_len, data, names, device):
    """{name: prediction averaged over the body's observations}, in the net's output units."""
    net.eval()
    rows = np.array([index for name in names for index in data.bodies[name]["obs"]], dtype=int)
    if not len(rows):
        return {}
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), 2048):
            chunk = rows[start:start + 2048]
            out.append(value(net, seq_len, torch.from_numpy(data.prop[chunk]).to(device),
                             torch.from_numpy(data.mask[chunk]).to(device)).cpu().numpy())
    out, result, position = np.concatenate(out), {}, 0
    for name in names:
        count = len(data.bodies[name]["obs"])
        result[name] = float(out[position:position + count].mean())
        position += count
    return result


def calibrate(torch, net, seq_len, data, names, scale, device):
    """Rescale the output layer so the starting critic is in the units of the targets.

    The value is a mean of per-limb linear outputs, so scaling the last layer's
    weights by a and its bias to a * bias + c turns every value v into a * v + c.
    """
    if not names:
        return
    before = predict(torch, net, seq_len, data, names, device)
    x = np.array([before[name] for name in names])
    y = (data.target(names) - scale[0]) / scale[1]
    if np.std(x) < 1e-8:
        a, c = 1.0, float(y.mean() - x.mean())
    else:
        a, c = np.polyfit(x, y, 1)
    last = net.decoder[-1]
    with torch.no_grad():
        last.weight.mul_(float(a))
        last.bias.mul_(float(a)).add_(float(c))


def split(data, names, seed, share=0.1):
    """Training and validation names; a body and its variants stay on the same side."""
    rng = np.random.RandomState(seed)
    by_cluster = defaultdict(set)
    for name in names:
        by_cluster[data.bodies[name]["cluster"]].add(data.bodies[name]["base"])
    held = set()
    for cluster in sorted(by_cluster):
        bases = sorted(by_cluster[cluster])
        rng.shuffle(bases)
        if len(bases) > 1:  # a cluster with a single body keeps it for training
            held.update(bases[:max(1, int(round(len(bases) * share)))])
    validation = [name for name in names if data.bodies[name]["base"] in held]
    return [name for name in names if data.bodies[name]["base"] not in held], validation


def fit(torch, start, seq_len, data, names, scale, seed, device, args):
    """Train a copy of `start` on `names`; returns the weights that ranked the validation bodies best."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    train, validation = split(data, names, seed)
    net = copy.deepcopy(start).to(device)
    calibrate(torch, net, seq_len, data, train, scale, device)
    rows = np.array([index for name in train for index in data.bodies[name]["obs"]])
    goal = np.array([(data.bodies[name]["target"] - scale[0]) / scale[1]
                     for name in train for _ in data.bodies[name]["obs"]], dtype=np.float32)
    prop, mask = torch.from_numpy(data.prop[rows]).to(device), torch.from_numpy(data.mask[rows]).to(device)
    goal = torch.from_numpy(goal).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    wanted = data.target(validation)

    def agreement():
        guess = predict(torch, net, seq_len, data, validation, device)
        return spearman([guess[name] for name in validation], wanted) or -1.0

    best, best_state, stale = agreement(), copy.deepcopy(net.state_dict()), 0
    for _ in range(args.epochs):
        net.train()
        order = rng.permutation(len(rows))
        for begin in range(0, len(order), args.batch_size):
            chunk = torch.from_numpy(order[begin:begin + args.batch_size]).to(device)
            loss = torch.nn.functional.smooth_l1_loss(value(net, seq_len, prop[chunk], mask[chunk]), goal[chunk])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        now = agreement()
        if now > best + 1e-4:
            best, best_state, stale = now, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    net.load_state_dict(best_state)
    return net, {"train_bodies": len(train), "validation_bodies": len(validation), "validation_rank_correlation": best}


def judge(guess, data, names):
    truth = {name: data.bodies[name]["target"] for name in names}
    return {"bodies": len(names),
            "rank_correlation": spearman([guess[name] for name in names], [truth[name] for name in names]),
            "top_decile_by_critic": top_mean(guess, truth, names)}


def within_body(guess, data):
    """Rank agreement after removing each body's own level: does the critic order the variants of one body?"""
    groups = defaultdict(list)
    for name in data.names():
        groups[data.bodies[name]["base"]].append(name)
    groups = [members for members in groups.values() if len(members) > 1]

    def centred(values):
        return [values[name] - np.mean([values[other] for other in members]) for members in groups for name in members]

    halves = [{name: float(np.mean([r for r, k in zip(data.bodies[name]["returns"], data.bodies[name]["replicates"])
                                    if k % 2 == offset] or [np.nan]))
               for members in groups for name in members} for offset in (0, 1)]
    truth = {name: data.bodies[name]["target"] for members in groups for name in members}
    return {"bodies": len(groups), "variants": sum(len(members) for members in groups),
            "rank_correlation": spearman(centred(guess), centred(truth)),
            "noise_ceiling_split_half": spearman(centred(halves[0]), centred(halves[1]))}


def latent_references(args, train, test, train_names, test_names):
    """Regressions from the latent code z to the return, fitted on the same training bodies."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    key_of = {}
    for path in args.selection:
        for body in json.loads(path.read_text())["bodies"]:
            key_of[body["name"]] = body["key"]
    keys = json.loads((args.clustering / "keys.json").read_text())
    row_of = {key: row for row, key in enumerate(keys)}
    latents = np.load(str(args.clustering / "latents.npy"), mmap_mode="r")

    def codes(names):
        return np.stack([np.asarray(latents[row_of[key_of[name]]], dtype=np.float32).reshape(-1) for name in names])

    plain = [name for name in train_names if train.bodies[name]["base"] == name and name in key_of]
    usable = [name for name in test_names if name in key_of]
    if len(plain) < 5 or len(usable) != len(test_names):
        return {}
    x, y = codes(plain), train.target(plain)
    models = {"ridge_on_z": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11))),
              "boosting_on_z": HistGradientBoostingRegressor(random_state=0)}
    result = {}
    for name, model in models.items():
        model.fit(x, y)
        result[name] = dict(judge(dict(zip(test_names, model.predict(codes(test_names)))), test, test_names),
                            train_bodies=len(plain))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", required=True, type=Path, help="policy snapshot: [actor_critic, ob_rms]")
    parser.add_argument("--train", required=True, nargs=2, action="append", type=Path, metavar=("ROWS", "OBS"))
    parser.add_argument("--test", required=True, nargs=2, action="append", type=Path, metavar=("ROWS", "OBS"))
    parser.add_argument("--variants", nargs=2, action="append", type=Path, metavar=("ROWS", "OBS"),
                        help="bodies with scaled variants, for the within-body test")
    parser.add_argument("--target", type=Path, action="append", help="rows with the returns to predict for the training bodies")
    parser.add_argument("--test-target", type=Path, action="append", help="the same for the test bodies")
    parser.add_argument("--init-critic", type=Path, help="start from a critic saved by an earlier run of this script")
    parser.add_argument("--sizes", type=int, nargs="*", default=[], help="numbers of distinct training bodies to try")
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--clustering", type=Path, help="directory with keys.json and latents.npy, for the z references")
    parser.add_argument("--selection", type=Path, action="append", default=[], help="selections that name the bodies' keys")
    parser.add_argument("--metric", default="window_reward_sum")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-scratch", action="store_true", help="skip the run from random weights")
    args = parser.parse_args(argv)

    for location in (ROOT / "derl", ROOT / "metamorph", ROOT):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    import torch
    import metamorph.algos.ppo.model  # noqa: F401  (the snapshot unpickles its classes)
    device = torch.device(args.device)
    actor_critic, _ = torch.load(str(args.snapshot), map_location="cpu", weights_only=False)
    seq_len, start = actor_critic.seq_len, actor_critic.v_net
    ppo_start = copy.deepcopy(start)
    saved = None
    if args.init_critic:
        saved = torch.load(str(args.init_critic), map_location="cpu", weights_only=False)
        start = copy.deepcopy(start)
        start.load_state_dict(saved["members"][0])

    def targets(paths):
        if not paths:
            return None
        return body_means([row for path in paths for row in load_rows(path)], args.metric)

    train = Rollouts(args.train, args.metric, targets(args.target))
    test = Rollouts(args.test, args.metric, targets(args.test_target))
    train_names, test_names = train.names(), test.names()
    plain = [name for name in train_names if train.bodies[name]["base"] == name]
    scale = (float(train.target(train_names).mean()), float(train.target(train_names).std()) or 1.0)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"snapshot": str(args.snapshot), "metric": args.metric, "target_from": [str(p) for p in args.target or []],
              "train": {"bodies": len(plain), "with_variants": len(train_names), "mean_return": scale[0], "sd_return": scale[1]},
              "test": {"bodies": len(test_names), "mean_return": float(test.target(test_names).mean()),
                       "top_decile_by_simulation": top_mean({n: test.bodies[n]["target"] for n in test_names},
                                                            {n: test.bodies[n]["target"] for n in test_names}, test_names)},
              "results": {}}
    results = report["results"]

    def show(label, entry):
        results[label] = entry
        print("{:34s} rank corr {:>6}   top 10% by critic {:>7}   (trained on {})".format(
            label, "n/a" if entry["rank_correlation"] is None else "{:.3f}".format(entry["rank_correlation"]),
            "n/a" if entry["top_decile_by_critic"] is None else "{:.1f}".format(entry["top_decile_by_critic"]),
            entry.get("train_bodies", "-")), flush=True)

    print("test bodies: {}   mean return {:.1f}   top 10% by simulation {:.1f}".format(
        len(test_names), report["test"]["mean_return"], report["test"]["top_decile_by_simulation"]))
    # References
    replicates = sorted({k for entry in test.bodies.values() for k in entry["replicates"]})
    if len(replicates) > 1 and not args.test_target:
        halves = [{name: np.mean([r for r, k in zip(test.bodies[name]["returns"], test.bodies[name]["replicates"])
                                  if k % 2 == offset]) for name in test_names} for offset in (0, 1)]
        report["test"]["noise_ceiling_split_half"] = spearman([halves[0][n] for n in test_names],
                                                              [halves[1][n] for n in test_names])
    if args.target or args.test_target:  # how far the returns to predict are from the rollouts' own
        report["test"]["own_return_vs_target"] = spearman([test.bodies[n]["own_return"] for n in test_names],
                                                          test.target(test_names))
        report["train"]["own_return_vs_target"] = spearman([train.bodies[n]["own_return"] for n in train_names],
                                                           train.target(train_names))
        show("zero-shot return itself", judge({n: test.bodies[n]["own_return"] for n in test_names}, test, test_names))
    show("PPO critic", judge({n: float(np.mean(test.bodies[n]["ppo"])) for n in test_names}, test, test_names))
    if args.init_critic:
        show("critic before fitting", judge(predict(torch, start.to(device), seq_len, test, test_names, device),
                                            test, test_names))
    cluster_mean = defaultdict(list)
    for name in plain:
        cluster_mean[train.bodies[name]["cluster"]].append(train.bodies[name]["target"])
    show("mean of the body's cluster", dict(judge(
        {n: float(np.mean(cluster_mean.get(test.bodies[n]["cluster"], [scale[0]]))) for n in test_names},
        test, test_names), train_bodies=len(plain)))
    if args.clustering:
        for label, entry in latent_references(args, train, test, train_names, test_names).items():
            show(label.replace("_", " "), entry)

    # The critic fitted on growing numbers of bodies (no variants), then on everything
    rng = np.random.RandomState(args.seed)
    by_cluster = defaultdict(list)
    for name in plain:
        by_cluster[train.bodies[name]["cluster"]].append(name)
    for members in by_cluster.values():
        rng.shuffle(members)
    for size in sorted(set(args.sizes)):
        if size >= len(plain):
            continue
        per = int(np.ceil(size / len(by_cluster)))
        chosen = sorted(name for members in by_cluster.values() for name in members[:per])
        net, info = fit(torch, start, seq_len, train, chosen, scale, args.seed, device, args)
        show("fitted on {} bodies".format(len(chosen)),
             dict(judge(predict(torch, net, seq_len, test, test_names, device), test, test_names), **info))
    net, info = fit(torch, start, seq_len, train, plain, scale, args.seed, device, args)
    show("fitted on all {} bodies".format(len(plain)),
         dict(judge(predict(torch, net, seq_len, test, test_names, device), test, test_names), **info))
    members, guesses = [], []
    for member in range(args.ensemble):
        net, info = fit(torch, start, seq_len, train, train_names, scale, args.seed + 1 + member, device, args)
        guess = predict(torch, net, seq_len, test, test_names, device)
        show("all bodies and variants, seed {}".format(member), dict(judge(guess, test, test_names), **info))
        members.append({key: tensor.cpu() for key, tensor in net.state_dict().items()})
        guesses.append([guess[name] for name in test_names])
    variants = Rollouts(args.variants, args.metric) if args.variants else None
    if members:
        guesses = np.array(guesses)
        mean = dict(zip(test_names, guesses.mean(axis=0)))
        entry = dict(judge(mean, test, test_names), train_bodies=len(train_names))
        if len(members) > 1:  # do the members disagree more where the ensemble is more wrong?
            error = np.abs(guesses.mean(axis=0) * scale[1] + scale[0] - test.target(test_names))
            entry["disagreement_vs_error"] = spearman(guesses.std(axis=0), error)
        show("ensemble of {}".format(len(members)), entry)
        torch.save({"members": members, "target_mean": scale[0], "target_sd": scale[1], "seq_len": seq_len,
                    "snapshot": str(args.snapshot)}, str(args.out / "critic.pt"))
        with open(str(args.out / "predictions_test.jsonl"), "w") as stream:
            for index, name in enumerate(test_names):
                stream.write(json.dumps({"name": name, "cluster": test.bodies[name]["cluster"],
                                         "prediction": float(guesses[:, index].mean() * scale[1] + scale[0]),
                                         "disagreement": float(guesses[:, index].std() * scale[1]),
                                         "return": test.bodies[name]["target"]}) + "\n")
        if variants is not None:
            names = variants.names()
            nets = []
            for state in members:
                net = copy.deepcopy(start).to(device)
                net.load_state_dict(state)
                nets.append(predict(torch, net, seq_len, variants, names, device))
            report["within_body"] = {
                "ensemble": within_body({n: float(np.mean([g[n] for g in nets])) for n in names}, variants),
                "ppo_critic": within_body({n: float(np.mean(variants.bodies[n]["ppo"])) for n in names}, variants)}
            print("ranking the scaled variants of one body: fitted critic {}   PPO critic {}   noise ceiling {}".format(
                *("n/a" if number is None else "{:.3f}".format(number) for number in (
                    report["within_body"]["ensemble"]["rank_correlation"],
                    report["within_body"]["ppo_critic"]["rank_correlation"],
                    report["within_body"]["ensemble"]["noise_ceiling_split_half"]))))
    if not args.no_scratch:
        blank = copy.deepcopy(ppo_start)
        for layer in blank.modules():
            if layer is blank:
                continue
            if hasattr(layer, "_reset_parameters"):  # attention layers
                layer._reset_parameters()
            elif hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for name, parameter in blank.named_parameters():
            if name.endswith("pos_embedding.pe"):  # a plain parameter, as in PositionalEncoding
                torch.nn.init.normal_(parameter)
        blank.init_weights()
        net, info = fit(torch, blank, seq_len, train, train_names, scale, args.seed, device, args)
        show("from random weights", dict(judge(predict(torch, net, seq_len, test, test_names, device), test, test_names), **info))
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pick the bodies a surrogate critic is trained and tested on.

For each latent cluster, the dataset bodies nearest to the cluster centre become
training bodies and a few others, drawn at random from the same cluster, are held
out. Every chosen body must reset and step in simulation; one that fails is
replaced by the next candidate. Output:

  selection.json        every chosen body: name, role, cluster, dataset key, distance
  walkers/              training bodies, the ENV.WALKER_DIR of tools/train_critic.py
  eval_walkers/         training and held-out bodies, for reproduction/critic_eval.py
"""
import argparse
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "critic_bodies_v1"
SPARE = 3  # extra candidates per cluster and role, used when a body fails the check


def rank_clusters(latents, labels, centers):
    """Per cluster: member rows sorted by distance to the centre, with the distances."""
    flat_centers = np.asarray(centers, dtype=np.float32).reshape(len(centers), -1)
    ranked = []
    for cluster in range(len(flat_centers)):
        members = np.flatnonzero(labels == cluster)
        block = np.asarray(latents[members], dtype=np.float32).reshape(len(members), -1)
        distance = np.linalg.norm(block - flat_centers[cluster], axis=1)
        order = np.argsort(distance, kind="stable")
        ranked.append((members[order], distance[order]))
    return ranked


def choose_candidates(ranked, per_cluster, heldout, seed, spread=False, excluded=frozenset()):
    """Candidate lists per cluster: nearest first for training, random for held-out.

    With spread, training bodies are the nearest one plus random members of the
    cluster, in an order that does not depend on per_cluster: a larger training
    set contains the smaller ones. Rows in `excluded` are never chosen. Held-out
    candidates never overlap the training candidates, spares included.
    Each candidate is (row, distance to centre, rank within the cluster).
    """
    rng = np.random.RandomState(seed)
    plan = []
    for members, distance in ranked:
        order = np.array([i for i in range(len(members)) if int(members[i]) not in excluded], dtype=int)
        if spread:
            order = np.concatenate([order[:1], rng.permutation(order[1:])])
        n_train = min(len(order), per_cluster + SPARE) if per_cluster else 0
        picks = order[n_train:] if spread else rng.permutation(order[n_train:])
        plan.append({role: [(int(members[i]), float(distance[i]), int(i)) for i in rows]
                     for role, rows in (("train", order[:n_train]), ("heldout", picks[:heldout + SPARE]))})
    return plan


def body_name(role, cluster, index, count, prefix=None):
    if role == "train" and count == 1 and not prefix:
        return "c{:02d}".format(cluster)
    suffix = chr(ord("a") + index) if count <= 26 else "_{:03d}".format(index)
    return "{}{:02d}{}".format(prefix or ("c" if role == "train" else "h"), cluster, suffix)


def read_payloads(tar_path, keys):
    """One sequential pass over the dataset tar; returns {key: {"xml": bytes, "pkl": bytes}}."""
    wanted, found, complete = set(keys), {}, 0
    with tarfile.open(str(tar_path)) as archive:
        for member in archive:
            stem, _, extension = os.path.basename(member.name).rpartition(".")
            if stem in wanted and extension in ("xml", "pkl") and member.isfile():
                entry = found.setdefault(stem, {})
                entry[extension] = archive.extractfile(member).read()
                complete += len(entry) == 2
                if complete == len(wanted):
                    break
            archive.members = []  # do not keep 1.5 million TarInfo objects
    missing = sorted(key for key in wanted if len(found.get(key, {})) != 2)
    if missing:
        raise SystemExit("Bodies missing xml/pkl in the tar: " + ", ".join(missing[:10]))
    return found


def simulation_tools(walker_dir):
    """Import the trainer's environment code for the fixed-body environment class."""
    for location in (ROOT / "derl", ROOT / "metamorph", ROOT):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    os.chdir(str(ROOT / "metamorph"))  # config asset paths are relative to it
    from metamorph.config import cfg
    cfg.merge_from_file("configs/ft.yaml")
    cfg.LOKI.FINETUNE = True  # envs/tasks/unimal_original.py; must be set before the env import
    cfg.MODEL.MAX_JOINTS, cfg.MODEL.MAX_LIMBS = 20, 12  # as tools/train_ppo.py
    cfg.ENV.WALKER_DIR = str(walker_dir)
    import metamorph.envs  # noqa: F401  registers Unimal-v0 before derl can
    from metamorph.envs.tasks.task import make_env
    from derl.config import cfg as derl_cfg
    from derl.envs.morphology import SymmetricUnimal
    derl_cfg.OUT_DIR = str(walker_dir)
    return cfg, make_env, SymmetricUnimal


def write_body(SymmetricUnimal, folder, name, payload):
    # Same call LOKI uses to put a dataset body on disk (ppo_loki.initialize_kmeans_cluster_xml).
    unimal = SymmetricUnimal(id_=name, init_pkl=payload["pkl"], init_xml=payload["xml"])
    unimal.save_random(str(folder / "xml"), str(folder / "unimal_init"))


def usable(cfg, make_env, name, steps=20):
    cfg.ENV.WALKERS = [name]
    try:
        env = make_env(name)
        observations = [env.reset()]
        for _ in range(steps):
            observations.append(env.step(env.action_space.sample())[0])
        env.close()
        if not all(np.isfinite(obs["proprioceptive"]).all() for obs in observations):
            return False, "non-finite observation"
        return True, ""
    except Exception as error:  # any failure disqualifies the body
        return False, "{}: {}".format(type(error).__name__, error)


def build(args):
    out = args.out_dir.resolve()
    if (out / "selection.json").exists() and not args.overwrite:
        raise SystemExit("selection.json exists; pass --overwrite or use a new --out-dir")
    clustering = args.clustering.resolve()
    keys = json.loads((clustering / "keys.json").read_text())
    labels = np.load(str(clustering / "labels.npy"))
    centers = np.load(str(clustering / "centers.npy"))
    lengths = np.load(str(clustering / "sequence_lengths.npy"))
    latents = np.load(str(clustering / "latents.npy"), mmap_mode="r")
    if not (len(keys) == len(labels) == len(lengths) == len(latents)):
        raise SystemExit("keys, labels, lengths and latents disagree in length")
    row_of = {key: row for row, key in enumerate(keys)}
    excluded = frozenset(row_of[body["key"]] for path in args.exclude_selection
                         for body in json.loads(path.read_text())["bodies"])
    plan = choose_candidates(rank_clusters(latents, labels, centers), args.per_cluster,
                             args.heldout_per_cluster, args.seed, args.spread, excluded)
    rows = sorted({row for cluster in plan for role in cluster.values() for row, _, _ in role})
    print("Reading {} candidate bodies from {}".format(len(rows), args.data_tar), flush=True)
    payloads = read_payloads(args.data_tar, [keys[row] for row in rows])

    train_dir, eval_dir = out / "walkers", out / "eval_walkers"
    for folder in (train_dir, eval_dir):
        for sub in ("xml", "unimal_init"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
    link = eval_dir / "tmp_samples" / "xml"  # where make_vec_envs(tmp_sample=True) looks
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to(Path("..") / "xml")
    cfg, make_env, SymmetricUnimal = simulation_tools(eval_dir)

    bodies, rejected = [], []
    for cluster, candidates in enumerate(plan):
        for role, wanted in (("train", args.per_cluster), ("heldout", args.heldout_per_cluster)):
            accepted = 0
            for row, distance, rank in candidates[role]:
                if accepted == wanted:
                    break
                name = body_name(role, cluster, accepted, wanted, args.name_prefix)
                write_body(SymmetricUnimal, eval_dir, name, payloads[keys[row]])
                ok, reason = usable(cfg, make_env, name)
                record = {"name": name, "role": role, "cluster": cluster, "key": keys[row],
                          "distance": distance, "rank": rank, "sequence_length": int(lengths[row])}
                if not ok:
                    rejected.append(dict(record, reason=reason))
                    for sub, suffix in (("xml", ".xml"), ("unimal_init", ".pkl")):
                        (eval_dir / sub / (name + suffix)).unlink()
                    continue
                if role == "train":
                    write_body(SymmetricUnimal, train_dir, name, payloads[keys[row]])
                bodies.append(record)
                accepted += 1
            if accepted < wanted:
                if not args.allow_short:
                    raise SystemExit("Cluster {} has too few usable {} bodies".format(cluster, role))
                print("Cluster {}: only {} of {} {} bodies".format(cluster, accepted, wanted, role), flush=True)
    selection = {"format": FORMAT, "clustering": str(clustering), "data_tar": str(args.data_tar),
                 "n_clusters": len(plan), "per_cluster": args.per_cluster,
                 "heldout_per_cluster": args.heldout_per_cluster, "seed": args.seed,
                 "spread": args.spread, "excluded": [str(path) for path in args.exclude_selection],
                 "cluster_sizes": np.bincount(labels, minlength=len(plan)).tolist(),
                 "bodies": bodies, "rejected": rejected}
    (out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print("Selected {} training and {} held-out bodies; {} candidates rejected".format(
        sum(b["role"] == "train" for b in bodies), sum(b["role"] == "heldout" for b in bodies),
        len(rejected)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clustering", required=True, type=Path,
                        help="output of cluster_epoch191.py (latents, labels, centers, keys)")
    parser.add_argument("--data-tar", required=True, type=Path, help="dataset tar with <key>.xml and <key>.pkl")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--per-cluster", type=int, default=1, help="training bodies per cluster")
    parser.add_argument("--heldout-per-cluster", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spread", action="store_true",
                        help="training bodies: the nearest to the centre, then random cluster members")
    parser.add_argument("--exclude-selection", type=Path, action="append", default=[],
                        help="selection.json whose bodies must not be chosen; repeatable")
    parser.add_argument("--name-prefix",
                        help="first letter of the body names (default: c for training, h for held-out bodies); "
                             "sets that are used together need different names")
    parser.add_argument("--allow-short", action="store_true",
                        help="accept clusters that hold fewer usable bodies than asked for")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.data_tar = args.data_tar.resolve(strict=True)
    build(args)


if __name__ == "__main__":
    main()

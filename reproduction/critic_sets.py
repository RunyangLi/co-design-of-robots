#!/usr/bin/env python3
"""Body sets derived from a selection written by critic_bodies.py.

variants  Randomly scaled variants of some bodies of each cluster (limb length,
          density, joint range, motor gear; metamorph.utils.attribute_jitter).
          Every variant is a body of its own, so it can be simulated and labelled
          like any other. Written as a walker directory with its own selection.
batches   Split some bodies of each cluster into training batches: one directory per
          batch with walkers/ (links to the body files) and a selection of its own,
          ready for scripts/train_critic40.sh --run-dir.
"""
import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def by_cluster(selection, role=None):
    groups = defaultdict(list)
    for body in selection["bodies"]:
        if role is None or body["role"] == role:
            groups[body["cluster"]].append(body)
    return groups


def variants(args):
    from lxml import etree
    for location in (ROOT / "metamorph", ROOT):
        if str(location) not in sys.path:
            sys.path.insert(0, str(location))
    import mujoco_py
    from metamorph.utils.attribute_jitter import jitter_xml

    selection = json.loads(args.selection.read_text())
    source, out = args.walker_dir.resolve(strict=True), args.out_dir.resolve()
    if (out / "selection.json").exists():
        raise SystemExit("selection.json exists in {}; use a new --out-dir".format(out))
    target = out / "eval_walkers"
    for sub in ("xml", "unimal_init"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    link = target / "tmp_samples" / "xml"  # where make_vec_envs(tmp_sample=True) looks
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to(Path("..") / "xml")

    rng = np.random.RandomState(args.seed)
    bodies = []
    for cluster, members in sorted(by_cluster(selection).items()):
        for body in members[:args.per_cluster]:
            xml_path = source / "xml" / (body["name"] + ".xml")
            pkl_path = source / "unimal_init" / (body["name"] + ".pkl")
            if args.include_base:
                shutil.copyfile(str(xml_path), str(target / "xml" / xml_path.name))
                shutil.copyfile(str(pkl_path), str(target / "unimal_init" / pkl_path.name))
                bodies.append(dict(body, base=body["name"], variant=0))
            plain = etree.tostring(etree.parse(str(xml_path)).getroot(), encoding="unicode")
            for index in range(1, args.variants + 1):
                name = "{}_j{}".format(body["name"], index)
                changed = jitter_xml(plain, args.scale, rng)
                mujoco_py.load_model_from_xml(changed)  # fails here if the variant is not a valid model
                (target / "xml" / (name + ".xml")).write_text(changed)
                # The metadata file describes the topology, which a variant shares with its base.
                shutil.copyfile(str(pkl_path), str(target / "unimal_init" / (name + ".pkl")))
                bodies.append(dict(body, name=name, base=body["name"], variant=index))
    result = {"format": "critic_variants_v1", "source_selection": str(args.selection.resolve()),
              "n_clusters": selection["n_clusters"], "per_cluster": args.per_cluster, "variants": args.variants,
              "scale": args.scale, "seed": args.seed, "include_base": args.include_base, "bodies": bodies}
    (out / "selection.json").write_text(json.dumps(result, indent=1) + "\n")
    print("Wrote {} bodies ({} variants each of up to {} bodies per cluster) to {}".format(
        len(bodies), args.variants, args.per_cluster, target))


def batches(args):
    selection = json.loads(args.selection.read_text())
    source, out = args.walker_dir.resolve(strict=True), args.out_dir.resolve()
    groups = by_cluster(selection)
    made = []
    for batch in range(args.batches):
        folder = out / "{}_{}".format(args.prefix, batch)
        if (folder / "selection.json").exists():
            raise SystemExit("{} exists; use a new --out-dir or --prefix".format(folder))
        for sub in ("xml", "unimal_init"):
            (folder / "walkers" / sub).mkdir(parents=True, exist_ok=True)
        chosen = []
        for cluster, members in sorted(groups.items()):
            start = args.skip + batch * args.per_cluster
            chosen += members[start:start + args.per_cluster]
        for body in chosen:
            for sub, suffix in (("xml", ".xml"), ("unimal_init", ".pkl")):
                (folder / "walkers" / sub / (body["name"] + suffix)).symlink_to(source / sub / (body["name"] + suffix))
        (folder / "selection.json").write_text(json.dumps(
            {"format": "critic_batch_v1", "source_selection": str(args.selection.resolve()),
             "source_walker_dir": str(source), "n_clusters": selection["n_clusters"], "bodies": chosen}, indent=1) + "\n")
        made.append((folder, len(chosen)))
    for folder, count in made:
        print("{} bodies -> {}".format(count, folder))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("variants", variants), ("batches", batches)):
        command = commands.add_parser(name)
        command.add_argument("--selection", required=True, type=Path)
        command.add_argument("--walker-dir", required=True, type=Path, help="directory with xml/ and unimal_init/")
        command.add_argument("--out-dir", required=True, type=Path)
        command.add_argument("--per-cluster", required=True, type=int, help="bodies taken from each cluster (per batch)")
        command.set_defaults(function=function)
        if name == "variants":
            command.add_argument("--variants", type=int, default=2, help="variants per body")
            command.add_argument("--scale", type=float, default=0.15)
            command.add_argument("--seed", type=int, default=0)
            command.add_argument("--include-base", action="store_true", help="also copy the unchanged bodies")
        else:
            command.add_argument("--batches", required=True, type=int)
            command.add_argument("--prefix", default="batch")
            command.add_argument("--skip", type=int, default=0, help="leave out the first bodies of each cluster")
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

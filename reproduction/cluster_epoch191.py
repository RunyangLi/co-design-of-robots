#!/usr/bin/env python3
"""Isolated, resumable reproduction of Loki's full-data latent clustering.

The source checkpoint and archive are read only.  This runner preserves the
official model forward followed by a SECOND posterior draw; it does not replace
the stochastic embedding with mu or replace full KMeans with MiniBatchKMeans.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FORMAT = "loki_epoch191_full_posterior_kmeans_v1"
EXTENSIONS = {".xml", ".pkl", ".pt"}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def file_identity(path):
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "bytes": stat.st_size,
            "device": stat.st_dev, "inode": stat.st_ino,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def output_info(path, root):
    path = Path(path)
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


class Progress:
    def __init__(self, output, expected_samples):
        self.output = output
        self.expected_samples = expected_samples
        self.started = time.monotonic()
        self.stage = None
        self.stage_started = self.started

    def update(self, stage, state="running", **details):
        if self.stage != stage:
            self.stage = stage
            self.stage_started = time.monotonic()
        processed = next((details[k] for k in ("processed_samples", "source_samples", "rows",
                                               "samples", "verified_samples") if k in details),
                         details.get("summary", {}).get("samples", 0))
        value = {"format": FORMAT, "stage": stage, "state": state,
                 "status": state, "processed_samples": processed,
                 "total_samples": self.expected_samples, "updated_unix": time.time(),
                 "elapsed_seconds": time.monotonic() - self.stage_started,
                 "updated_utc": utc_now(), "process_id": os.getpid(),
                 "process_elapsed_seconds": time.monotonic() - self.started}
        value.update(details)
        atomic_json(self.output / "status.json", value)
        print(json.dumps(value, sort_keys=True), flush=True)


def receipt_path(output, stage):
    return output / "stages" / (stage + ".json")


def checked_receipt(output, stage, fingerprint, progress):
    path = receipt_path(output, stage)
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if not receipt.get("completed") or receipt.get("fingerprint") != fingerprint:
        raise ValueError("Incompatible stage receipt: " + str(path))
    progress.update(stage, "verifying_resume", files=len(receipt["outputs"]))
    for item in receipt["outputs"]:
        artifact = output / item["path"]
        if (not artifact.is_file() or artifact.stat().st_size != item["bytes"]
                or sha256_file(artifact) != item["sha256"]):
            raise ValueError("Stage output failed checksum verification: " + str(artifact))
    progress.update(stage, "resumed", summary=receipt["summary"])
    return receipt


def finish_stage(output, stage, fingerprint, paths, summary, started, progress):
    receipt = {"format": FORMAT, "completed": True, "fingerprint": fingerprint,
               "completed_utc": utc_now(), "seconds": time.monotonic() - started,
               "summary": summary,
               "outputs": [output_info(path, output) for path in paths]}
    atomic_json(receipt_path(output, stage), receipt)
    progress.update(stage, "completed", summary=summary, seconds=receipt["seconds"])
    return receipt


def provenance(args, output, progress):
    progress.update("provenance")
    path = output / "provenance.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    identities = {"checkpoint": file_identity(args.checkpoint),
                  "data_tar": file_identity(args.data_tar)}
    inputs = {}
    for name, identity in identities.items():
        cached = old.get("inputs", {}).get(name)
        digest = (cached["sha256"] if cached and cached["identity"] == identity
                  else sha256_file(identity["path"]))
        inputs[name] = {"identity": identity, "sha256": digest}
    sources = {name: sha256_file(ROOT / name) for name in
               ("vae/model.py", "vae/webdata.py", "tools/util.py",
                "reproduction/parallel_embedding.py")}
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "numpy", "scikit-learn", "webdataset", "threadpoolctl")}
    parameters = {"seed": args.seed, "n_clusters": args.n_clusters,
                  "batch_size": args.batch_size, "device": args.device,
                  "num_gpus": args.num_gpus,
                  "expected_samples": args.expected_samples,
                  "cpu_threads": args.cpu_threads,
                  "architecture": {"num_layers": 4, "n_tokens": 11, "d_token": 14,
                                   "d_depth": 32, "hid_dim": 32, "n_head": 4, "factor": 8},
                  "embedding": "official_full_forward_then_second_posterior_draw",
                  "kmeans": {"n_init": 10, "algorithm": "lloyd", "max_iter": 300,
                             "tol": 0.0001, "copy_x": True},
                  "determinism": {"python_numpy_torch_seed": args.seed,
                                  "deterministic_algorithms": True,
                                  "cudnn_benchmark": False,
                                  "cudnn_deterministic": True,
                                  "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}}
    if args.num_gpus > 1:
        from reproduction.parallel_embedding import strategy
        parameters["parallel_embedding"] = strategy(
            args.num_gpus, args.batch_size, args.seed, args.cpu_threads)
        parameters["determinism"]["seed_scope"] = "Base seed above; each worker uses its recorded rank-derived seed, not a shared single-GPU RNG stream"
    else:
        parameters["parallel_embedding"] = {
            "mode": "original_single_device_embedding",
            "batch_size_per_worker": args.batch_size,
            "num_gpus": 1 if args.device.startswith("cuda") else 0,
            "seed": args.seed,
            "posterior_sampling": "full VAE forward then SECOND posterior draw"}
    value = {"format": FORMAT, "inputs": inputs, "source_sha256": sources,
             "versions": versions, "python": sys.version,
             "parameters": parameters,
             "source_data_modified": False,
             "runner_sha256": sha256_file(__file__)}
    # File timestamps are used only to reuse a previously computed input hash;
    # hashes and algorithm parameters bind every completed stage.
    binding = {"format": FORMAT, "input_sha256": {k: v["sha256"] for k, v in inputs.items()},
               "source_sha256": sources, "versions": versions, "parameters": parameters,
               "runner_sha256": value["runner_sha256"]}
    fingerprint = stable_hash(binding)
    if old and old.get("fingerprint") != fingerprint:
        raise ValueError("Output directory belongs to different inputs/parameters; use a new --out-dir")
    value["fingerprint"] = fingerprint
    atomic_json(path, value)
    return value, fingerprint


def check_input_identities(proof):
    for info in proof["inputs"].values():
        if file_identity(info["identity"]["path"]) != info["identity"]:
            raise ValueError("Source input changed during reproduction: " + info["identity"]["path"])


def embed(args, output, fingerprint, progress):
    if args.num_gpus > 1:
        return embed_parallel(args, output, fingerprint, progress)
    import numpy as np
    import torch
    from torch.nn.functional import one_hot
    from tools.util import (D_TOKEN, N_TOKENS, CONTINUOUS_TOKEN, CATEGORY_TOKEN,
                            BINARY_TOKEN, THETA_CLASS, PHI_CLASS, JOINTX_CLASS,
                            JOINTY_CLASS, validity_check)
    from vae.model import Model_VAE
    from vae.webdata import FilteredTensorWebDataset, data_decoder, get_webdataloader

    previous = checked_receipt(output, "embedding", fingerprint, progress)
    if previous:
        return previous
    started = time.monotonic()
    progress.update("embedding", rows=0, total=args.expected_samples)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested CUDA device is unavailable")
        torch.cuda.manual_seed_all(args.seed)
    model = Model_VAE(4, N_TOKENS, D_TOKEN, 32, 32, n_head=4, factor=8)
    model.load_state_dict(torch.load(str(args.checkpoint), map_location="cpu", weights_only=True))
    model = model.to(device)
    model.eval()
    dataset = FilteredTensorWebDataset(str(args.data_tar), input_dim=D_TOKEN,
                                       filter=lambda sample: True).decode(data_decoder)
    dataloader = get_webdataloader(dataset, batch_size=args.batch_size)
    temporary = output / "latents.partial.npy"
    latent_file = output / "latents.npy"
    latents = np.lib.format.open_memmap(str(temporary), mode="w+", dtype=np.float32,
                                      shape=(args.expected_samples, 11, 32))
    keys, lengths, rejected = [], [], []
    seen = set()
    total = 0
    with torch.no_grad():
        for batch_index, (batch_keys, cpu_x, cpu_mask) in enumerate(dataloader):
            cpu_x = cpu_x.float().masked_fill(cpu_mask.float() == 0, 0)
            if tuple(cpu_x.shape[1:]) != (11, D_TOKEN):
                raise ValueError("Unexpected source tensor shape: " + str(tuple(cpu_x.shape)))
            x = cpu_x.to(device)
            x_con, x_cat, x_binary, x_depth = x.split(
                [CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN, 1], dim=-1)
            classes = [THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS]
            categorical = torch.cat([one_hot(x_cat[:, :, i].long(), num_classes=classes[i])
                                     for i in range(CATEGORY_TOKEN)], dim=-1)
            x_num = torch.cat([x_con, categorical, x_binary], dim=-1)
            # Keep both posterior RNG draws of the official clustering script.
            _, _, _, mu_z, logvar_z = model(x_num, x_depth)
            latent_batch = model.VAE.reparameterize(mu_z, logvar_z).detach().cpu().numpy()
            if not np.isfinite(latent_batch).all():
                raise ValueError("Nonfinite posterior embeddings")
            for j, key in enumerate(batch_keys):
                key = str(key)
                if key in seen:
                    raise ValueError("Duplicate source key: " + key)
                seen.add(key)
                total += 1
                if total > args.expected_samples:
                    raise ValueError("Source has more than --expected-samples samples")
                try:
                    sequence_length = validity_check(cpu_x[j], cpu_x[j, :, -1:])
                    if sequence_length < 4:
                        raise ValueError("Official clustering requires sequence length >= 4")
                except ValueError as error:
                    rejected.append({"key": key, "reason": str(error)})
                    continue
                latents[len(keys)] = latent_batch[j]
                keys.append(key)
                lengths.append(sequence_length)
            progress.update("embedding", rows=len(keys), source_samples=total,
                            rejected=len(rejected), total=args.expected_samples,
                            batch=batch_index + 1, seconds=time.monotonic() - started)
    latents.flush()
    del latents
    atomic_json(output / "rejected_samples.json", rejected)
    if total != args.expected_samples or len(keys) != args.expected_samples:
        raise ValueError("Full-data clustering requires exactly {} valid samples; saw {}, accepted {}"
                         .format(args.expected_samples, total, len(keys)))
    os.replace(str(temporary), str(latent_file))
    atomic_json(output / "keys.json", keys)
    sequence_file = output / "sequence_lengths.npy"
    with (output / "sequence_lengths.partial.npy").open("wb") as stream:
        np.save(stream, np.asarray(lengths, dtype=np.int16), allow_pickle=False)
    os.replace(str(output / "sequence_lengths.partial.npy"), str(sequence_file))
    values, counts = np.unique(lengths, return_counts=True)
    summary = {"samples": len(keys), "source_samples": total, "rejected_samples": len(rejected),
               "shape": [len(keys), 11, 32], "dtype": "float32",
               "sequence_length_counts": {str(int(v)): int(c) for v, c in zip(values, counts)}}
    return finish_stage(output, "embedding", fingerprint,
                        [latent_file, output / "keys.json", sequence_file,
                         output / "rejected_samples.json"], summary, started, progress)


def embed_parallel(args, output, fingerprint, progress):
    """Read the tar once; bound GPU work and preserve the source key/row order."""
    import numpy as np
    import torch
    from tools.util import D_TOKEN, validity_check
    from vae.webdata import FilteredTensorWebDataset, data_decoder, get_webdataloader
    from reproduction.parallel_embedding import ParallelEmbeddingPool, strategy

    previous = checked_receipt(output, "embedding", fingerprint, progress)
    if previous:
        return previous
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise ValueError("--num-gpus > 1 requires CUDA")
    visible = torch.cuda.device_count()
    if args.num_gpus > visible:
        raise ValueError("Requested {} logical GPUs, but only {} are visible; keep the scheduler's CUDA_VISIBLE_DEVICES"
                         .format(args.num_gpus, visible))
    parameters = strategy(args.num_gpus, args.batch_size, args.seed, args.cpu_threads)
    progress.update("embedding", rows=0, source_samples=0, num_gpus=args.num_gpus,
                    batch_size_per_worker=args.batch_size, total=args.expected_samples,
                    parallel_strategy=parameters)
    # The parent performs decoding/validation only. Model construction and all
    # device tensors belong exclusively to the spawned GPU workers.
    torch.set_num_threads(parameters["parent_cpu_threads"])
    dataset = FilteredTensorWebDataset(str(args.data_tar), input_dim=D_TOKEN,
                                       filter=lambda sample: True).decode(data_decoder)
    dataloader = get_webdataloader(dataset, batch_size=args.batch_size)
    temporary = output / "latents.partial.npy"
    latent_file = output / "latents.npy"
    latents = np.lib.format.open_memmap(str(temporary), mode="w+", dtype=np.float32,
                                      shape=(args.expected_samples, 11, 32))
    keys, lengths, rejected = [], [], []
    seen = set()
    written = np.zeros(args.expected_samples, dtype=np.bool_)
    counters = {"source_samples": 0, "written_rows": 0, "returned_source_samples": 0,
                "prepared_batches": 0, "completed_batches": 0}
    worker_receipt = output / "embedding_workers.json"

    def batches():
        for batch_index, (batch_keys, cpu_x, cpu_mask) in enumerate(dataloader):
            cpu_x = cpu_x.float().masked_fill(cpu_mask.float() == 0, 0)
            if tuple(cpu_x.shape[1:]) != (11, D_TOKEN) or len(batch_keys) != len(cpu_x):
                raise ValueError("Unexpected source tensor/key batch shape")
            row_start = len(keys)
            accepted_positions = []
            for position, key in enumerate(batch_keys):
                key = str(key)
                if key in seen:
                    raise ValueError("Duplicate source key: " + key)
                seen.add(key)
                counters["source_samples"] += 1
                if counters["source_samples"] > args.expected_samples:
                    raise ValueError("Source has more than --expected-samples samples")
                try:
                    length = validity_check(cpu_x[position], cpu_x[position, :, -1:])
                    if length < 4:
                        raise ValueError("Official clustering requires sequence length >= 4")
                except ValueError as error:
                    rejected.append({"key": key, "reason": str(error)})
                    continue
                accepted_positions.append(position)
                keys.append(key)
                lengths.append(length)
            counters["prepared_batches"] += 1
            yield {"batch_index": batch_index, "row_start": row_start, "row_stop": len(keys),
                   "accepted_positions": accepted_positions, "source_samples": len(cpu_x),
                   "values": np.ascontiguousarray(cpu_x.numpy(), dtype=np.float32)}

    pool = ParallelEmbeddingPool(args.checkpoint, args.num_gpus, args.seed, args.cpu_threads)
    try:
        with pool:
            for metadata, latent_batch in pool.results(batches()):
                start, stop = metadata["row_start"], metadata["row_stop"]
                positions = metadata["accepted_positions"]
                if (not isinstance(latent_batch, np.ndarray) or latent_batch.dtype != np.float32
                        or latent_batch.shape != (metadata["source_samples"], 11, 32)
                        or not np.isfinite(latent_batch).all()):
                    raise ValueError("Worker returned invalid embedding shape/dtype/values")
                if (not 0 <= start <= stop <= len(keys) or stop - start != len(positions)
                        or written[start:stop].any()
                        or any(not 0 <= position < len(latent_batch) for position in positions)):
                    raise ValueError("Worker batch-to-source row mapping is invalid or duplicated")
                latents[start:stop] = latent_batch[positions]
                written[start:stop] = True
                counters["written_rows"] += stop - start
                counters["returned_source_samples"] += metadata["source_samples"]
                counters["completed_batches"] += 1
                progress.update("embedding", rows=counters["written_rows"],
                                source_samples=counters["source_samples"],
                                rejected=len(rejected), total=args.expected_samples,
                                completed_batches=counters["completed_batches"],
                                prepared_batches=counters["prepared_batches"],
                                submitted_batches=sum(row["submitted_batches"] for row in pool.stats),
                                last_completed_batch=metadata["batch_index"],
                                num_gpus=args.num_gpus, gpu_workers=pool.stats,
                                seconds=time.monotonic() - started)
        atomic_json(output / "rejected_samples.json", rejected)
        if (counters["source_samples"] != args.expected_samples
                or counters["returned_source_samples"] != args.expected_samples
                or len(keys) != args.expected_samples or len(lengths) != len(keys)
                or counters["written_rows"] != len(keys) or not written.all()
                or counters["completed_batches"] != counters["prepared_batches"]
                or sum(row["submitted_batches"] for row in pool.stats) != counters["prepared_batches"]):
            raise ValueError("Full-data multi-GPU embedding did not cover every source sample and output row exactly once: "
                             + json.dumps(counters, sort_keys=True))
        latents.flush()
        del latents
        os.replace(str(temporary), str(latent_file))
        atomic_json(output / "keys.json", keys)
        sequence_file = output / "sequence_lengths.npy"
        with (output / "sequence_lengths.partial.npy").open("wb") as stream:
            np.save(stream, np.asarray(lengths, dtype=np.int16), allow_pickle=False)
        os.replace(str(output / "sequence_lengths.partial.npy"), str(sequence_file))
        values, counts = np.unique(lengths, return_counts=True)
        workers = {"completed": True, "strategy": parameters, "gpu_workers": pool.stats,
                   "counts": counters, "seconds": time.monotonic() - started,
                   "timing_definition": "Per-worker compute_seconds includes CPU preparation and H2D/forward/second posterior draw/D2H; excludes queue and initializer time.",
                   "measured_performance_claim": None}
        atomic_json(worker_receipt, workers)
        summary = {"samples": len(keys), "source_samples": counters["source_samples"],
                   "rejected_samples": len(rejected), "shape": [len(keys), 11, 32],
                   "dtype": "float32", "parallel_embedding": workers,
                   "sequence_length_counts": {str(int(v)): int(c) for v, c in zip(values, counts)}}
        return finish_stage(output, "embedding", fingerprint,
                            [latent_file, output / "keys.json", sequence_file,
                             output / "rejected_samples.json", worker_receipt], summary, started, progress)
    except BaseException as error:
        # No embedding receipt is published on failure. Partial mmap data may
        # remain for diagnosis, but a retry restarts this unfinished stage.
        atomic_json(output / "rejected_samples.json", rejected)
        atomic_json(worker_receipt, {"completed": False, "strategy": parameters,
                                    "gpu_workers": pool.stats, "counts": counters,
                                    "seconds": time.monotonic() - started,
                                    "error": str(error), "error_type": type(error).__name__})
        raise


def fit_kmeans(args, output, fingerprint, progress):
    import numpy as np
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    previous = checked_receipt(output, "kmeans", fingerprint, progress)
    if previous:
        return previous
    started = time.monotonic()
    progress.update("kmeans", samples=args.expected_samples, n_clusters=args.n_clusters,
                    n_init=10, max_iter=300)
    latents = np.load(str(output / "latents.npy"), mmap_mode="r", allow_pickle=False)
    if latents.shape != (args.expected_samples, 11, 32) or latents.dtype != np.float32:
        raise ValueError("Unexpected latent shape/dtype")
    with threadpool_limits(limits=args.cpu_threads):
        estimator = KMeans(n_clusters=args.n_clusters, random_state=args.seed,
                           n_init=10, algorithm="lloyd", max_iter=300, tol=1e-4,
                           copy_x=True, verbose=1).fit(latents.reshape(len(latents), -1))
    labels = estimator.labels_.astype(np.int32)
    centers = estimator.cluster_centers_.reshape(args.n_clusters, 11, 32).astype(np.float32)
    if not np.isfinite(centers).all():
        raise ValueError("Nonfinite KMeans centers")
    counts = np.bincount(labels, minlength=args.n_clusters)
    if (counts == 0).any():
        raise ValueError("KMeans produced an empty cluster")
    lengths = np.load(str(output / "sequence_lengths.npy"), allow_pickle=False)
    by_cluster = {}
    for label in range(args.n_clusters):
        values, frequency = np.unique(lengths[labels == label], return_counts=True)
        by_cluster[str(label)] = {str(int(v)): int(c) for v, c in zip(values, frequency)}
    for name, array in (("labels.npy", labels), ("centers.npy", centers)):
        temporary = output / (name + ".partial")
        with temporary.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        os.replace(str(temporary), str(output / name))
    summary = {"samples": len(labels), "n_clusters": args.n_clusters,
               "inertia": float(estimator.inertia_), "n_iter": int(estimator.n_iter_),
               "label_counts": {str(i): int(counts[i]) for i in range(args.n_clusters)},
               "sequence_length_counts_by_cluster": by_cluster,
               "centers_shape": list(centers.shape),
               "parameters": {"n_init": 10, "algorithm": "lloyd", "max_iter": 300,
                              "tol": 1e-4, "random_state": args.seed}}
    atomic_json(output / "cluster_statistics.json", summary)
    return finish_stage(output, "kmeans", fingerprint,
                        [output / "labels.npy", output / "centers.npy",
                         output / "cluster_statistics.json"], summary, started, progress)


def member_identity(member):
    path = Path(member.name)
    if (not member.isfile() or path.name != member.name or path.suffix not in EXTENSIONS
            or not path.stem.isdigit()):
        raise ValueError("Unexpected archive member: " + member.name)
    return path.stem, path.suffix


class HashingReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.bytes = 0

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        self.bytes += len(data)
        return data


def update_payload_chain(chain, member, digest):
    chain.update(json.dumps([member.name, member.size, digest], separators=(",", ":")).encode()
                 + b"\n")


def verify_cluster(path, expected_keys, expected_chain, progress, label):
    chain = hashlib.sha256()
    current, extensions = None, set()
    observed = set()
    member_count = 0
    with tarfile.open(str(path), "r|") as source:
        for member in source:
            key, extension = member_identity(member)
            if key != current:
                if current is not None and extensions != EXTENSIONS:
                    raise ValueError("Incomplete output sample: " + current)
                if key in observed or key not in expected_keys:
                    raise ValueError("Duplicate/unexpected output sample: " + key)
                current, extensions = key, set()
                observed.add(key)
            if extension in extensions:
                raise ValueError("Duplicate output member: " + member.name)
            extensions.add(extension)
            with source.extractfile(member) as handle:
                reader = HashingReader(handle)
                while reader.read(1024 * 1024):
                    pass
            if reader.bytes != member.size:
                raise ValueError("Truncated output member: " + member.name)
            update_payload_chain(chain, member, reader.digest.hexdigest())
            member_count += 1
            # Python 3.8 TarFile retains TarInfo objects even in streaming mode.
            source.members.clear()
    if current is not None and extensions != EXTENSIONS:
        raise ValueError("Incomplete final output sample: " + current)
    if observed != expected_keys or member_count != len(expected_keys) * 3:
        raise ValueError("Cluster output membership mismatch")
    if chain.hexdigest() != expected_chain:
        raise ValueError("Cluster payload SHA256 chain differs from source")
    progress.update("packaging", state="verifying_outputs", cluster=label,
                    verified_samples=len(observed), verified_members=member_count)
    return {"samples": len(observed), "members": member_count,
            "payload_chain_sha256": chain.hexdigest(),
            "all_member_payload_hashes_verified": True}


def package(args, output, fingerprint, progress):
    import numpy as np

    previous = checked_receipt(output, "artifacts", fingerprint, progress)
    if previous:
        return previous
    started = time.monotonic()
    keys = json.loads((output / "keys.json").read_text())
    labels = np.load(str(output / "labels.npy"), allow_pickle=False)
    if len(keys) != args.expected_samples or labels.shape != (len(keys),):
        raise ValueError("Key/label count mismatch")
    if len(set(keys)) != len(keys) or (labels < 0).any() or (labels >= args.n_clusters).any():
        raise ValueError("Invalid key/label mapping")
    mapping = {key: int(label) for key, label in zip(keys, labels)}
    expected_keys = [set() for _ in range(args.n_clusters)]
    for key, label in mapping.items():
        expected_keys[label].add(key)
    destination = output / "cluster_tars"
    destination.mkdir(exist_ok=True)
    final_paths = [destination / ("latent_cluster{}_{}.tar".format(args.n_clusters, i))
                   for i in range(args.n_clusters)]
    temporary_paths = [path.with_name(path.name + ".partial") for path in final_paths]
    writers = []
    chains = [hashlib.sha256() for _ in range(args.n_clusters)]
    seen, current, extensions = set(), None, set()
    member_count = 0
    progress.update("packaging", samples=0, members=0, total=args.expected_samples)
    try:
        writers = [tarfile.open(str(path), "w") for path in temporary_paths]
        with tarfile.open(str(args.data_tar), "r|") as source:
            for member in source:
                key, extension = member_identity(member)
                if key != current:
                    if current is not None and extensions != EXTENSIONS:
                        raise ValueError("Incomplete source sample: " + current)
                    if key in seen or key not in mapping:
                        raise ValueError("Duplicate/unexpected source sample: " + key)
                    current, extensions = key, set()
                    seen.add(key)
                if extension in extensions:
                    raise ValueError("Duplicate source member: " + member.name)
                extensions.add(extension)
                label = mapping[key]
                with source.extractfile(member) as handle:
                    reader = HashingReader(handle)
                    writers[label].addfile(copy.copy(member), reader)
                    writers[label].members.clear()
                if reader.bytes != member.size:
                    raise ValueError("Truncated source member: " + member.name)
                update_payload_chain(chains[label], member, reader.digest.hexdigest())
                member_count += 1
                source.members.clear()
                if member_count % 30000 == 0:
                    progress.update("packaging", samples=len(seen), members=member_count,
                                    total=args.expected_samples,
                                    seconds=time.monotonic() - started)
        if current is not None and extensions != EXTENSIONS:
            raise ValueError("Incomplete final source sample: " + current)
        if seen != set(mapping) or member_count != args.expected_samples * 3:
            raise ValueError("Source partition did not cover every sample exactly once")
    finally:
        for writer in writers:
            writer.close()
    clusters = {}
    for i, temporary in enumerate(temporary_paths):
        clusters[str(i)] = verify_cluster(temporary, expected_keys[i], chains[i].hexdigest(),
                                           progress, i)
    for temporary, final in zip(temporary_paths, final_paths):
        os.replace(str(temporary), str(final))
    summary = {"samples": len(seen), "members": member_count, "clusters": clusters,
               "source_scans_for_partition": 1, "source_files_modified": False,
               "payload_verification": "SHA256 of every member; ordered per-cluster chain matched on reread"}
    atomic_json(output / "artifact_validation.json", summary)
    return finish_stage(output, "artifacts", fingerprint,
                        final_paths + [output / "artifact_validation.json"], summary, started, progress)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-tar", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-clusters", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4096,
                        help="Samples per model batch; with multiple GPUs this is PER worker, not a global batch")
    parser.add_argument("--device", default="cuda:0",
                        help="Single-device target (including cpu); multi-GPU mode uses logical cuda:0..N-1")
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="1 keeps the original single-device path; N>1 spawns one model per visible logical GPU, with rank-specific posterior RNG streams")
    parser.add_argument("--cpu-threads", type=int, default=32,
                        help="CPU thread budget; multi-GPU embedding splits it across parent and workers and requires at least N+1")
    parser.add_argument("--expected-samples", type=int, default=500000,
                        help="Strict source and accepted sample count; production default is all 500000")
    parser.add_argument("--stop-after", choices=("embedding", "kmeans", "artifacts"), default="artifacts")
    args = parser.parse_args()
    if (args.n_clusters <= 0 or args.batch_size <= 0 or args.cpu_threads <= 0 or args.num_gpus <= 0
            or args.expected_samples < args.n_clusters):
        parser.error("Counts must be positive and expected-samples must be >= n-clusters")
    if args.num_gpus > 1 and args.device not in ("cuda", "cuda:0"):
        parser.error("--num-gpus > 1 uses logical cuda:0..N-1; set --device cuda:0 and select physical GPUs with CUDA_VISIBLE_DEVICES or the scheduler")
    if args.num_gpus > 1 and args.cpu_threads < args.num_gpus + 1:
        parser.error("--num-gpus N requires --cpu-threads >= N+1 for parent decoding and GPU workers")
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.data_tar = args.data_tar.resolve(strict=True)
    args.out_dir = args.out_dir.resolve()
    return args


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.out_dir, args.expected_samples)
    with (args.out_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            proof, fingerprint = provenance(args, args.out_dir, progress)
            embedding = embed(args, args.out_dir, fingerprint, progress)
            kmeans, artifacts = None, None
            check_input_identities(proof)
            if args.stop_after != "embedding":
                kmeans = fit_kmeans(args, args.out_dir, fingerprint, progress)
                if args.stop_after != "kmeans":
                    artifacts = package(args, args.out_dir, fingerprint, progress)
            check_input_identities(proof)
            summary = {"format": FORMAT, "completed": args.stop_after == "artifacts",
                       "completed_through": args.stop_after, "fingerprint": fingerprint,
                       "counts": embedding["summary"],
                       "metrics": kmeans["summary"] if kmeans else None,
                       "artifacts": artifacts["outputs"] if artifacts else [],
                       "artifact_validation": artifacts["summary"] if artifacts else None,
                       "stages": {"embedding": embedding,
                                  "kmeans": kmeans, "artifacts": artifacts},
                       "provenance": proof, "completed_utc": utc_now()}
            atomic_json(args.out_dir / "summary.json", summary)
            progress.update("pipeline", "completed", completed_through=args.stop_after,
                            fingerprint=fingerprint, processed_samples=args.expected_samples)
        except BaseException as error:
            progress.update("pipeline", "failed", error=str(error),
                            error_type=type(error).__name__)
            raise


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

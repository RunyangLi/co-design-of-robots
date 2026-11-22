#!/usr/bin/env python3
"""CPU-only diagnostics of completed Loki clusters; never refit the clustering."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits


FORMAT = "loki_cluster_diagnostics_v1"
PARAMETERS = {"seed": 0, "silhouette_requested_samples": 5000,
              "pca_requested_samples": 10000, "pca_components": 2,
              "pca_solver": "randomized", "nearest_per_cluster": 3,
              "distance": "euclidean", "standardization": "none",
              "original_space": "flattened original sampled posterior latent, 11 x 32 = 352 dimensions",
              "pca_purpose": "Visualization only; KMeans and quality metrics remain in the original space"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", prefix="." + path.name + ".", dir=str(path.parent), delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(str(temporary), str(path))


def load_json(path):
    return json.loads(Path(path).read_text())


def save_plot(figure, path, cluster_dir, caption):
    with tempfile.NamedTemporaryFile(prefix="." + path.name + ".", suffix=".png", dir=str(path.parent), delete=False) as handle:
        temporary = Path(handle.name)
    try:
        figure.savefig(str(temporary), format="png", dpi=165, bbox_inches="tight", facecolor="white")
        os.replace(str(temporary), str(path))
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(figure)
    return {"path": str(path.relative_to(cluster_dir)), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "caption": caption}


def sources(cluster_dir, summary):
    expected = {}
    for stage in ["embedding", "kmeans"]:
        receipt_path = cluster_dir / "stages" / (stage + ".json")
        if not receipt_path.is_file():
            continue
        receipt = load_json(receipt_path)
        if not receipt.get("completed") or receipt.get("fingerprint") != summary.get("fingerprint"):
            raise ValueError("Clustering stage receipt is incomplete or inconsistent: " + str(receipt_path))
        expected.update({item["path"]: item for item in receipt.get("outputs", [])})
    result = {}
    for name in ["latents.npy", "labels.npy", "centers.npy", "keys.json", "sequence_lengths.npy", "summary.json"]:
        path = cluster_dir / name
        stat = path.stat()
        digest = sha256_file(path)
        prior = expected.get(name)
        if prior and (digest != prior["sha256"] or stat.st_size != prior["bytes"]):
            raise ValueError("Clustering source checksum mismatch: " + str(path))
        result[name] = {"path": str(path.resolve()), "bytes": stat.st_size, "sha256": digest,
                        "identity": {"device": stat.st_dev, "inode": stat.st_ino,
                                     "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns},
                        "matches_upstream_receipt": True if prior else None}
    return result


def cached_result(cluster_dir, fingerprint):
    path = cluster_dir / "diagnostics.json"
    if not path.is_file():
        return None
    try:
        previous = load_json(path)
        if previous.get("completed") is not True or previous.get("fingerprint") != fingerprint:
            return None
        for item in previous.get("plots", {}).values():
            artifact = cluster_dir / item["path"]
            if not artifact.is_file() or artifact.stat().st_size != item["bytes"] or sha256_file(artifact) != item["sha256"]:
                return None
        if len(previous.get("plots", {})) != 4:
            return None
        return previous
    except (ValueError, KeyError, OSError):
        return None


def metric_value(function, *args):
    value = float(function(*args))
    if not math.isfinite(value):
        raise ValueError("Nonfinite diagnostic metric from " + function.__name__)
    return value


def compute(run_dir, cpu_threads):
    started = time.time()
    cluster_dir = run_dir / "clustering"
    if not cluster_dir.is_dir():
        raise ValueError("Clustering output directory does not exist")
    summary = load_json(cluster_dir / "summary.json")
    if summary.get("completed") is not True or summary.get("completed_through") != "artifacts":
        raise ValueError("Diagnostics require a completed clustering/artifact summary")
    original = sources(cluster_dir, summary)
    parameters = dict(PARAMETERS, cpu_threads=cpu_threads)
    versions = {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__}
    binding = {"format": FORMAT, "clustering_fingerprint": summary.get("fingerprint"),
               "source_sha256": {name: info["sha256"] for name, info in original.items()},
               "parameters": parameters, "versions": versions, "runner_sha256": sha256_file(__file__)}
    fingerprint = stable_hash(binding)
    previous = cached_result(cluster_dir, fingerprint)
    if previous:
        print(json.dumps({"completed": True, "cache_reused": True, "diagnostics": str(cluster_dir / "diagnostics.json"), "fingerprint": fingerprint}), flush=True)
        return previous
    print(json.dumps({"stage": "diagnostics", "status": "computing", "fingerprint": fingerprint}), flush=True)
    latent_array = np.load(str(cluster_dir / "latents.npy"), mmap_mode="r", allow_pickle=False)
    labels = np.load(str(cluster_dir / "labels.npy"), allow_pickle=False)
    centers = np.load(str(cluster_dir / "centers.npy"), allow_pickle=False)
    lengths = np.load(str(cluster_dir / "sequence_lengths.npy"), allow_pickle=False)
    keys = load_json(cluster_dir / "keys.json")
    n = len(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or len(latent_array) != n or len(keys) != n or len(lengths) != n:
        raise ValueError("Latents, integer labels, keys and sequence lengths are not aligned")
    if not n or len(set(keys)) != n:
        raise ValueError("Source sample keys are empty or not unique")
    k = len(centers)
    if (labels < 0).any() or (labels >= k).any():
        raise ValueError("Labels lie outside original center indices")
    # Float64 metric arithmetic preserves the source coordinates; no scaling,
    # projection, filtering, model inference or clustering fit is performed.
    x = np.asarray(latent_array.reshape(n, -1), dtype=np.float64)
    center_matrix = np.asarray(centers.reshape(k, -1), dtype=np.float64)
    if center_matrix.shape[1] != x.shape[1] or not np.isfinite(x).all() or not np.isfinite(center_matrix).all():
        raise ValueError("Invalid or nonfinite source latent coordinates")
    counts = np.bincount(labels, minlength=k)
    probabilities = counts.astype(np.float64) / n
    entropy = float(-np.sum(probabilities[probabilities > 0] * np.log(probabilities[probabilities > 0])))
    distribution = {"counts": {str(i): int(value) for i, value in enumerate(counts)},
                    "coefficient_of_variation_population": float(counts.std(ddof=0) / counts.mean()),
                    "entropy_nats": entropy, "normalized_entropy": entropy / math.log(k) if k > 1 else None,
                    "min_count": int(counts.min()), "max_count": int(counts.max()),
                    "empty_clusters": int((counts == 0).sum())}
    sample_n = min(PARAMETERS["silhouette_requested_samples"], n)
    sample_indices = np.random.RandomState(0).choice(n, sample_n, replace=False)
    sampled_labels = labels[sample_indices]
    silhouette = {"value": None, "status": "undefined", "sample_count": sample_n,
                  "requested_sample_count": 5000, "is_subset": sample_n < n,
                  "seed": 0, "sampling": "uniform without replacement; not stratified",
                  "sampled_clusters": int(len(np.unique(sampled_labels))),
                  "sampled_row_indices_sha256": hashlib.sha256(sample_indices.astype("<i8").tobytes()).hexdigest()}
    full_metrics = {"sample_count": n, "space": PARAMETERS["original_space"], "calinski_harabasz": None,
                    "davies_bouldin": None, "status": "undefined"}
    with threadpool_limits(limits=cpu_threads):
        if 1 < len(np.unique(sampled_labels)) < sample_n:
            silhouette.update(value=metric_value(silhouette_score, x[sample_indices], sampled_labels), status="computed")
        else:
            silhouette["reason"] = "Silhouette requires between 2 and sample_count-1 observed labels"
        if 1 < len(np.unique(labels)) < n:
            full_metrics.update(calinski_harabasz=metric_value(calinski_harabasz_score, x, labels),
                                davies_bouldin=metric_value(davies_bouldin_score, x, labels), status="computed")
        else:
            full_metrics["reason"] = "CH/DB require between 2 and sample_count-1 observed labels"
        pca_n = min(PARAMETERS["pca_requested_samples"], n)
        pca_indices = np.random.RandomState(0).choice(n, pca_n, replace=False)
        if min(pca_n, x.shape[1]) < 2:
            raise ValueError("PCA visualization requires at least 2 rows and 2 dimensions")
        pca = PCA(n_components=2, svd_solver="randomized", random_state=0)
        coordinates = pca.fit_transform(x[pca_indices])
        projected_centers = pca.transform(center_matrix)
    pca_info = {"purpose": PARAMETERS["pca_purpose"], "sample_count": pca_n, "requested_sample_count": 10000,
                "seed": 0, "solver": "randomized", "fit_on": "fixed uniform sample of original latent coordinates",
                "sampled_row_indices_sha256": hashlib.sha256(pca_indices.astype("<i8").tobytes()).hexdigest(),
                "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
                "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
                "center_projection": projected_centers.tolist(), "original_kmeans_space_unchanged": True}
    length_values = np.unique(lengths)
    length_matrix = np.zeros((len(length_values), k), dtype=np.int64)
    for i, value in enumerate(length_values):
        length_matrix[i] = np.bincount(labels[lengths == value], minlength=k)
    examples = {}
    for label in range(k):
        indices = np.flatnonzero(labels == label)
        if not len(indices):
            examples[str(label)] = []
            continue
        delta = x[indices] - center_matrix[label]
        squared = np.einsum("ij,ij->i", delta, delta)
        positions = np.lexsort((indices, squared))[:3]
        examples[str(label)] = [{"row_index": int(indices[pos]), "sample_key": str(keys[int(indices[pos])]),
                                 "distance_to_assigned_original_center": float(np.sqrt(squared[pos])),
                                 "sequence_length": int(lengths[int(indices[pos])])} for pos in positions]
    plot_dir = cluster_dir / "diagnostics_plots"
    plot_dir.mkdir(exist_ok=True)
    plots = {}
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(np.arange(k), counts, color="#0072b2")
    ax.set_xticks(np.arange(k)); ax.set_xticklabels(np.arange(k), fontsize=8)
    ax.set(xlabel="Original KMeans cluster label", ylabel="Samples", title="Cluster sizes | N={} | CV={:.4f} | normalized entropy={}".format(n, distribution["coefficient_of_variation_population"], "{:.4f}".format(distribution["normalized_entropy"]) if k > 1 else "undefined"))
    ax.grid(axis="y", alpha=.2); fig.tight_layout()
    plots["cluster_sizes"] = save_plot(fig, plot_dir / "cluster_sizes.png", cluster_dir, "原始簇大小；CV 为总体标准差除以均值，entropy 以 log(K) 归一化。")
    fig, ax = plt.subplots(figsize=(14, 5))
    image = ax.imshow(np.log1p(length_matrix), aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_xticks(np.arange(k)); ax.set_xticklabels(np.arange(k), fontsize=8)
    ax.set_yticks(np.arange(len(length_values))); ax.set_yticklabels(length_values)
    ax.set(xlabel="Original KMeans cluster label", ylabel="Encoded sequence length", title="Sequence length x cluster | color = log(1 + count)")
    fig.colorbar(image, ax=ax, label="log(1 + sample count)")
    if length_matrix.size <= 600:
        for i in range(len(length_values)):
            for j in range(k):
                if length_matrix[i, j]:
                    ax.text(j, i, str(length_matrix[i, j]), ha="center", va="center", fontsize=5,
                            color="white" if image.norm(np.log1p(length_matrix[i, j])) > .65 else "black")
    fig.tight_layout()
    plots["sequence_length_heatmap"] = save_plot(fig, plot_dir / "sequence_length_heatmap.png", cluster_dir, "序列长度 × 原始簇标签。色阶为 log(1+样本数)，格内数字为原始样本计数。")
    fig, ax = plt.subplots(figsize=(11, 8))
    dots = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=labels[pca_indices], cmap="turbo", vmin=-.5,
                      vmax=k-.5, s=5, alpha=.55, linewidths=0, rasterized=True)
    ax.scatter(projected_centers[:, 0], projected_centers[:, 1], c=np.arange(k), cmap="turbo", vmin=-.5,
               vmax=k-.5, marker="X", s=100, edgecolors="black", linewidths=.7)
    for label, point in enumerate(projected_centers):
        ax.annotate(str(label), point, xytext=(4, 4), textcoords="offset points", fontsize=7,
                    bbox={"facecolor": "white", "alpha": .7, "edgecolor": "none", "pad": .3})
    ax.set(xlabel="PC1 ({:.2%} explained variance)".format(pca.explained_variance_ratio_[0]),
           ylabel="PC2 ({:.2%} explained variance)".format(pca.explained_variance_ratio_[1]),
           title="PCA visualization only | uniform seed-0 sample N={} | X = original {} centers".format(pca_n, k))
    fig.colorbar(dots, ax=ax, label="Original cluster label"); ax.grid(alpha=.15); fig.tight_layout()
    plots["pca_projection"] = save_plot(fig, plot_dir / "pca_projection.png", cluster_dir, "固定 seed 0 抽样的 PCA 二维可视化，X 为原始 KMeans 中心的投影；不是 KMeans 实际聚类空间。")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    quality = [("Silhouette\nseed-0 uniform sample n={}".format(sample_n), silhouette["value"], "Higher is better"),
               ("Calinski-Harabasz\nall n={}".format(n), full_metrics["calinski_harabasz"], "Higher is better"),
               ("Davies-Bouldin\nall n={}".format(n), full_metrics["davies_bouldin"], "Lower is better")]
    for ax, (label, value, direction) in zip(axes, quality):
        ax.set_title(label, fontsize=11); ax.set_xticks([]); ax.set_xlabel(direction)
        if value is None:
            ax.text(.5, .5, "Undefined", transform=ax.transAxes, ha="center")
        else:
            ax.bar([0], [value], width=.5, color="#009e73")
            ax.text(.5, .92, "{:.6g}".format(value), transform=ax.transAxes, ha="center", va="top")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Quality metrics in original latent space | separate score scales", fontsize=13)
    fig.tight_layout()
    plots["quality_metrics"] = save_plot(fig, plot_dir / "quality_metrics.png", cluster_dir, "原始 352 维空间的质量指标：silhouette 为最多 5,000 个固定子样本，CH 和 DB 使用完整数据，各面板量纲不同。")
    # Upstream arrays and receipts are immutable inputs. Refuse to attest a
    # result if any input identity changed during the diagnostic computation.
    for name, info in original.items():
        stat = (cluster_dir / name).stat()
        if stat.st_size != info["bytes"] or stat.st_mtime_ns != info["identity"]["mtime_ns"] or stat.st_ctime_ns != info["identity"]["ctime_ns"]:
            raise ValueError("Clustering source changed during diagnostics: " + name)
    result = {"format": FORMAT, "completed": True, "status": "completed", "fingerprint": fingerprint,
              "clustering_fingerprint": summary.get("fingerprint"), "binding": binding,
              "parameters": parameters, "source_files": original, "samples": n,
              "n_clusters": k, "features": x.shape[1], "cluster_distribution": distribution,
              "silhouette": silhouette, "full_data_metrics": full_metrics, "pca": pca_info,
              "sequence_length_by_cluster": {"sequence_lengths": [int(value) for value in length_values],
                  "cluster_labels": list(range(k)), "counts": length_matrix.tolist()},
              "nearest_center_examples": examples,
              "nearest_center_definition": "Three assigned samples nearest their original KMeans center by exact Euclidean distance; ties ordered by original row index; no relabeling",
              "plots": plots, "labels_or_original_data_modified": False,
              "wall_seconds": time.time()-started,
              "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    atomic_json(cluster_dir / "diagnostics.json", result)
    print(json.dumps({"completed": True, "cache_reused": False, "diagnostics": str(cluster_dir / "diagnostics.json"),
                      "samples": n, "silhouette": silhouette["value"], "full_data_metrics": full_metrics,
                      "wall_seconds": result["wall_seconds"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if not args.run_dir.is_absolute() or args.cpu_threads < 1:
        parser.error("--run-dir must be absolute and --cpu-threads must be positive")
    cluster_dir = args.run_dir / "clustering"
    if not cluster_dir.is_dir():
        print("Clustering output directory does not exist", file=sys.stderr)
        return 1
    with (cluster_dir / "diagnostics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            compute(args.run_dir, args.cpu_threads)
        except Exception as error:
            failure = {"format": FORMAT, "completed": False, "status": "failed", "error": str(error),
                       "traceback": traceback.format_exc(), "parameters": dict(PARAMETERS, cpu_threads=args.cpu_threads),
                       "updated_unix": time.time(), "run_dir": str(args.run_dir)}
            atomic_json(cluster_dir / "diagnostics.json", failure)
            print(json.dumps(failure), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

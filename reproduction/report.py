#!/usr/bin/env python3
"""Render an evidence-based Loki reproduction report without external services."""
import argparse
import base64
import contextlib
import datetime as dt
import hashlib
import html
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import tempfile
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
STATUS_ZH = {
    "completed": "已完成", "complete": "已完成", "done": "已完成",
    "succeeded": "已完成", "success": "已完成", "finished": "已完成",
    "running": "进行中", "in_progress": "进行中", "started": "进行中",
    "pending": "待开始", "queued": "待开始", "not_started": "待开始",
    "failed": "失败", "error": "失败", "blocked": "受阻",
    "cancelled": "已取消", "canceled": "已取消", "partial": "部分完成",
    "retry_pending": "等待重试", "stopped": "已停止", "paused": "已暂停", "preparing": "准备中",
    "running_single_cluster": "单簇试跑进行中", "completed_single_cluster": "单簇试跑已完成",
    "single_cluster_completed": "单簇试跑已完成", "single_cluster_complete": "单簇试跑已完成",
    "cancelled_by_user": "用户已取消", "stopped_by_user": "用户已停止（历史）",
}
PHASES = [("clustering", "潜空间聚类", 40), ("evolution", "40 簇形态与策略进化", 40),
          ("evaluation", "下游独立策略评估", 4000), ("finetune", "多形态策略微调", 40)]
LIMITS_ZH = [
    "训练集包含 500,000 个样本，来自官方相似图连通分量代表与补齐样本；不能称为 500,000 个唯一或独立形态。",
    "VAE 使用用户指定的第 191 epoch 权重；原训练完成 500 epoch，第 191 epoch 是已有验证检查点中的最低重建损失点。",
    "VAE 的 key % 10 == 0 验证集用于选模型；已有 10 样本重建检查并非独立测试集，也不证明物理稳定性或运动性能。",
    "计划采用单个进化随机种子 3429；下游评估使用 5 个种子。只有实际完成并有产物的运行才计入实测结果。",
    "本机使用 GPU 1；论文报告的 6 张 A40 与本机硬件和并行规模不同，不能直接宣称论文算力或时间指标已复现。",
    "聚类、进化、评估和微调的阶段完成度分别报告；进行中或待开始的阶段不等于完整论文复现。",
]
LIMITS_EN = [
    "500,000 samples include connected-component representatives and padding, not 500,000 unique morphologies.",
    "The user-selected VAE is epoch 191, the best observed validation checkpoint in a completed 500-epoch run.",
    "The validation holdout selected the VAE. Ten reconstruction examples are not an independent test or a locomotion evaluation.",
    "One evolution seed (3429) and five evaluation seeds are planned. Only completed artifacts count as measurements.",
    "Local GPU 1 differs from the paper's six A40 GPUs; hardware, parallelism, wall time and compute claims are not matched.",
    "Clustering, evolution, evaluation and fine-tuning are reported separately; incomplete stages are not a full reproduction.",
]


def read_json(path, warnings):
    try:
        with Path(path).open() as handle:
            result = json.load(handle)
        return result if isinstance(result, (dict, list)) else {}
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as error:
        warnings.append("无法读取 {}：{}".format(path, error))
        return {}


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def display(value):
    if value is None:
        return "尚无数据"
    if isinstance(value, float):
        return "{:.8g}".format(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def status_name(value):
    return STATUS_ZH.get(str(value), str(value) if value else "待开始")


def font_setup():
    for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                 "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"]:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            prop = font_manager.FontProperties(fname=path)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            # Noto's TTC contains CFF outlines; Type 3 avoids a mismatched
            # TrueType font declaration in PDF readers such as Poppler.
            plt.rcParams["pdf.fonttype"] = 3 if path.endswith(".ttc") else 42
            return True
    return False


def collect_cluster_metrics(summary, status):
    merged = dict(mapping(status))
    merged.update(mapping(summary))
    for key in ["metrics", "kmeans", "clustering", "parameters"]:
        merged.update(mapping(merged.get(key)))
    raw_counts = next((merged[key] for key in ["cluster_counts", "label_counts", "cluster_sizes"]
                       if key in merged), None)
    if raw_counts is None:
        candidate = merged.get("counts")
        if isinstance(candidate, list) or (isinstance(candidate, dict) and candidate and
                                          all(str(key).isdigit() for key in candidate)):
            raw_counts = candidate
    counts = []
    if isinstance(raw_counts, dict):
        counts = [(str(k), v) for k, v in raw_counts.items() if number(v)]
        counts.sort(key=lambda item: int(item[0]) if item[0].isdigit() else 1000000)
    elif isinstance(raw_counts, list):
        for i, value in enumerate(raw_counts):
            if number(value):
                counts.append((str(i), value))
            elif isinstance(value, dict):
                size = value.get("count", value.get("size", value.get("samples")))
                if number(size):
                    counts.append((str(value.get("cluster", value.get("label", i))), size))
    if not counts and isinstance(merged.get("clusters"), list):
        for i, item in enumerate(merged["clusters"]):
            item = mapping(item)
            value = item.get("count", item.get("size", item.get("samples")))
            if number(value):
                counts.append((str(item.get("cluster", item.get("label", i))), value))
    keys = ["n_clusters", "num_clusters", "n_samples", "samples", "n_features", "inertia",
            "inertia_", "n_iter", "n_iter_", "algorithm", "random_state", "seed", "n_init",
            "wall_seconds", "elapsed_seconds", "status", "stage", "processed_samples", "total_samples",
            "embedding", "latent_kind"]
    metrics = {key: merged[key] for key in keys if key in merged}
    if counts:
        metrics["reported_clusters"] = len(counts)
        metrics["assigned_samples"] = sum(value for _, value in counts)
        metrics["smallest_cluster"] = min(value for _, value in counts)
        metrics["largest_cluster"] = max(value for _, value in counts)
    source_counts = mapping(mapping(summary).get("counts"))
    for key in ["source_samples", "rejected_samples", "shape", "dtype"]:
        if key in source_counts:
            metrics[key] = source_counts[key]
    archive_check = mapping(mapping(summary).get("artifact_validation"))
    if archive_check:
        metrics["archive_samples"] = archive_check.get("samples")
        metrics["archive_members"] = archive_check.get("members")
        checked = mapping(archive_check.get("clusters"))
        metrics["payload_verified_clusters"] = sum(
            mapping(item).get("all_member_payload_hashes_verified") is True for item in checked.values())
    return counts, metrics


def stage_progress(state, downstream, cluster_status, cluster_summary, scope=None):
    result = []
    scope = mapping(scope)
    single = scope.get("mode") == "single_cluster"
    jobs = [job for name, job in mapping(state.get("jobs")).items()
            if not single or mapping(job).get("stage") != "evolution" or name == scope.get("selected_job")]
    for phase, label, default_total in PHASES:
        record = dict(mapping(mapping(mapping(downstream).get("stage_counts")).get(phase)))
        if "planned" in record:
            record.setdefault("total", record["planned"])
        if "complete" in record:
            record.setdefault("completed", record["complete"])
        record.update(mapping(mapping(downstream).get(phase)))
        record.update(mapping(mapping(state.get("stages")).get(phase)))
        phase_jobs = [item for item in jobs if mapping(item).get("stage") == phase]
        done = sum(mapping(item).get("status") in ["completed", "success", "succeeded", "done"] for item in phase_jobs)
        running = sum(mapping(item).get("status") == "running" for item in phase_jobs)
        failed = sum(mapping(item).get("status") in ["failed", "error"] for item in phase_jobs)
        status = record.get("status")
        if phase == "clustering":
            status = status or mapping(cluster_status).get("status") or mapping(cluster_summary).get("status")
            if mapping(cluster_summary).get("completed") is True:
                status = "completed"
                cluster_counts, _ = collect_cluster_metrics(cluster_summary, cluster_status)
                if cluster_counts:
                    record["completed"] = min(len(cluster_counts), record.get("total", default_total))
        if not status:
            status = "running" if running else "pending"
        total = record.get("total", default_total)
        if single and phase == "evolution":
            total = 1
            label = "单簇形态与策略进化（cluster{:02d}）".format(scope.get("cluster", 0))
            record.update(completed=done, running=running, failed=failed)
        elif single and phase in ("evaluation", "finetune"):
            total, status = 0, "cancelled_by_user"
            record.update(completed=0, running=0, failed=0)
        elif single and phase == "clustering":
            label += "（历史证据）"
        result.append({"stage": phase, "label": label, "status": status,
                       "status_zh": status_name(status), "total": total,
                       "completed": record.get("completed", done),
                       "running": record.get("running", running), "failed": record.get("failed", failed),
                       "source": "pipeline_state.stages" if phase in mapping(state.get("stages")) else "available evidence"})
    return result


def selected_cluster_evidence(run_dir, state, scope, warnings):
    identifier = scope.get("selected_job", "evolution_cluster_00")
    job = mapping(mapping(state.get("jobs")).get(identifier))
    output = Path(job.get("output_dir") or run_dir / "evolution" / "cluster_{:02d}".format(scope.get("cluster", 0)))
    path = output / "training_progress.json"
    measured = mapping(read_json(path, warnings)) or mapping(job.get("training_progress"))
    finished = job.get("status") in ("completed", "complete", "done", "success", "succeeded")
    value = measured.get("mean_reward")
    curve = [(index, value) for index, value in enumerate(measured.get("reward_curve", [])) if number(value)]
    records = []
    if number(value):
        records.append({"stage": "evolution", "cluster": scope.get("cluster", 0),
                        "job_id": identifier, "status": job.get("status"), "source": str(path),
                        "measurements": {"mean_reward" if finished else "partial_reward": value}})
    curves = ([{"source": str(path) + ".reward_curve", "context": {"job_id": identifier,
                "cluster": scope.get("cluster", 0), "stage": "evolution"},
                "x": [index for index, _ in curve], "values": [value for _, value in curve]}] if curve else [])
    return records, curves, measured, job


def supersede_batch_eta(run_dir, scope, warnings):
    """A scope change invalidates every former full-batch time estimate."""
    path = run_dir / "performance_estimate.json"
    previous = mapping(read_json(path, warnings))
    if previous.get("obsolete") is True and previous.get("status") == "superseded":
        return previous
    value = {"format": "loki_performance_estimate_scope_status_v1", "status": "superseded",
             "obsolete": True, "full_batch_eta_enabled": False, "execution_scope": scope,
             "superseded_unix": time.time(),
             "reason": "用户取消整批复现，当前仅保留选定单簇试跑；原40簇/4000评估/40微调ETA不再适用。"}
    if previous:
        value["historical_estimate"] = previous
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return value


def reward_evidence(value):
    records, curves = [], []
    reward_keys = {"reward", "mean_reward", "reward_mean", "average_reward", "avg_reward", "best_reward",
                   "final_reward", "episode_reward", "episode_return", "mean_return", "eval_reward",
                   "partial_reward", "top10_mean_reward", "legacy_best3_seed_mean", "legacy_top10_mean"}
    visited = [0]

    def visit(item, path, context, depth):
        visited[0] += 1
        if depth > 10 or visited[0] > 100000:
            return
        if isinstance(item, dict):
            local = dict(context)
            for key in ["stage", "cluster", "cluster_id", "task", "seed", "job_id", "status", "elite_id",
                        "agents_with_all_five_seeds"]:
                if isinstance(item.get(key), (str, int, float)):
                    local[key] = item[key]
            if isinstance(item.get("source"), str):
                local["artifact_source"] = item["source"]
            found = {key: val for key, val in item.items() if key.lower() in reward_keys and number(val)}
            if found:
                records.append(dict(local, source=path, measurements=found))
            for key, val in item.items():
                child_context = dict(local)
                if key in ["evolution", "evaluation", "finetune", "task_metrics"]:
                    child_context["stage"] = key
                visit(val, path + "." + str(key), child_context, depth + 1)
        elif isinstance(item, list):
            if len(item) > 1 and all(number(x) or x is None for x in item) and any(word in path.lower() for word in ["reward", "return"]):
                finite = [(i, x) for i, x in enumerate(item) if number(x)]
                if finite and len(curves) < 12:
                    curves.append({"source": path, "context": context,
                                   "x": [i for i, _ in finite], "values": [x for _, x in finite]})
            else:
                for i, val in enumerate(item):
                    visit(val, path + "[{}]".format(i), context, depth + 1)
    visit(value, "downstream_summary", {}, 0)
    return records[:10000], curves


def atomic_bytes(path, content):
    path = Path(path)
    with tempfile.NamedTemporaryFile(prefix="." + path.name + ".", dir=str(path.parent), delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(str(temporary), str(path))


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def refresh_downstream(run_dir, warnings):
    """Refresh only the local read-only summary interface, never run jobs."""
    path = ROOT / "reproduction/downstream.py"
    if not path.is_file():
        return
    try:
        spec = importlib.util.spec_from_file_location("loki_report_downstream_summary", str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with contextlib.redirect_stdout(io.StringIO()):
            module.summarize(argparse.Namespace(run_dir=str(run_dir)))
    except Exception as error:
        warnings.append("下游摘要刷新失败，沿用已有文件：{}".format(error))


def active_progress(state):
    records = []
    for name, raw_job in mapping(state.get("jobs")).items():
        job = mapping(raw_job)
        if job.get("status") != "running" and name not in state.get("active_jobs", []):
            continue
        measured = mapping(job.get("training_progress")) or mapping(job.get("progress"))
        budget = mapping(job.get("budget"))
        samples = "completed_training_steps" not in measured
        completed = measured.get("processed_samples") if samples else measured.get("completed_training_steps")
        total = measured.get("total_samples", measured.get("total")) if samples else budget.get("actual_training_steps", budget.get("max_state_action_pairs"))
        records.append({"job_id": name, "stage": job.get("stage"), "status": job.get("status"),
                        "stage_detail": measured.get("stage"), "completed_units": completed,
                        "planned_units": total, "unit": "samples" if samples else "environment steps",
                        "mean_reward_partial": measured.get("mean_reward"), "log": job.get("log"),
                        "command": job.get("command")})
    return records


def task_aggregation(downstream, protocol):
    """Display only complete-five-seed cohorts; never derive best-of-seed scores."""
    configured = mapping(mapping(protocol).get("evaluation")).get("tasks", [])
    raw_tasks = [item for item in mapping(downstream).get("task_metrics", []) if isinstance(item, dict)]
    names = list(configured) or [item.get("task") for item in raw_tasks if item.get("task")]
    if not names:
        names = ["obstacle", "many_obstacle", "bump", "patrol", "incline", "push_box_incline", "manipulation_ball", "exploration"]
    records, agent_records = [], []
    for name in names:
        item = next((row for row in raw_tasks if row.get("task") == name), {})
        count = item.get("agents_with_all_five_seeds", 0)
        eligible = number(count) and count >= 10
        primary = item.get("top10_mean_reward")
        legacy = item.get("legacy_top10_mean")
        records.append({"task": name, "agents_with_all_five_seeds": count,
                        "all5_top10_mean_reward": primary if eligible and number(primary) else None,
                        "legacy_best3_top10_mean": legacy if eligible and number(legacy) else None,
                        "source": "downstream_summary.task_metrics"})
        for agent in item.get("agents", []):
            if not isinstance(agent, dict):
                continue
            agent_records.append({"task": name, "elite_id": agent.get("elite_id"),
                                  "all5_seed_mean": agent.get("mean_reward"),
                                  "legacy_best3_seed_mean": agent.get("legacy_best3_seed_mean"),
                                  "source": "downstream_summary.task_metrics.agents (complete-five-seed cohort)"})
    return records, agent_records


def cluster_interpretation(diagnostics):
    """Describe measured separation and projection limits without a pass/fail claim."""
    zh, en = [], []
    silhouette = mapping(diagnostics.get("silhouette"))
    full = mapping(diagnostics.get("full_data_metrics"))
    pca = mapping(diagnostics.get("pca"))
    value = silhouette.get("value")
    if number(value) and abs(value) < .05:
        zh.append("固定 seed 0 的 {} 样本 silhouette 为 {:.6f}，接近 0。该子样本提示当前 352 维后验 latent 的簇间分离较弱、重叠较多；不能把它解读为清晰分开的形态类别。".format(silhouette.get("sample_count"), value))
        en.append("The fixed-seed {}-sample silhouette is {:.6f}, close to zero. This subset indicates weak separation and substantial overlap in the original 352-D posterior latent space, not clearly separated morphology classes.".format(silhouette.get("sample_count"), value))
    elif number(value):
        zh.append("固定抽样 silhouette 为 {:.6f}；它仅衡量当前潜变量距离下的内部簇分离，不能替代下游控制实测。".format(value))
        en.append("The sampled silhouette is {:.6f}; it measures internal latent-distance separation, not downstream control performance.".format(value))
    if number(full.get("calinski_harabasz")) and number(full.get("davies_bouldin")):
        zh.append("完整数据 CH={:.2f}、DB={:.4f}。这些内部指标没有可跨数据集直接判优的阈值；缺少同数据对照时，不能仅凭这些数值认定聚类质量好。".format(full["calinski_harabasz"], full["davies_bouldin"]))
        en.append("Full-data CH={:.2f} and DB={:.4f} are internal comparison metrics, not universal quality thresholds; these values alone do not establish good clustering.".format(full["calinski_harabasz"], full["davies_bouldin"]))
    zh.append("{} 个簇全部有样本只说明 KMeans 分配完整，本身不证明聚类质量、形态语义或策略复用效果好；下游效用仍需正式 RL 进化与评估结果。".format(diagnostics.get("n_clusters")))
    en.append("Nonempty clusters only confirm an allocation, not morphology semantics, good separation, or useful policy sharing. Downstream utility awaits formal RL evolution and evaluation.")
    variance = pca.get("explained_variance_ratio_sum")
    if number(variance):
        zh.append("PCA 在固定抽取的 {} 个样本上拟合，前两轴仅保留 {:.2%} 的抽样方差。因此二维散点图只能辅助审阅，不能据其视觉重叠或分离判断原始 352 维空间的聚类质量。".format(pca.get("sample_count"), variance))
        en.append("PCA was fitted on {} fixed sampled rows; two components retain only {:.2%} of that sample's variance. The 2-D view is for review only and cannot establish clustering quality in the original 352-D space.".format(pca.get("sample_count"), variance))
    return {"zh": zh, "en": en}


def figure_data(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def html_table(headers, rows):
    return "<table><thead><tr>" + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers) + \
           "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + html.escape(display(x)) + "</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table>"


def text_pages(pdf, title, lines, chinese):
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(str(line), width=88 if chinese else 105, break_long_words=True) or [""])
    for start in range(0, max(1, len(wrapped)), 43):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.08, .95, title, size=17, weight="bold", va="top")
        fig.text(.08, .9, "\n".join(wrapped[start:start + 43]), size=9.2, va="top", linespacing=1.6)
        pdf.savefig(fig)
        plt.close(fig)


def generate(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    warnings = []
    scope = mapping(read_json(run_dir / "execution_scope.json", warnings))
    single = scope.get("mode") == "single_cluster"
    if not single:
        refresh_downstream(run_dir, warnings)
    inputs = {
        "protocol": run_dir / "protocol.json", "pipeline_state": run_dir / "pipeline_state.json",
        "execution_scope": run_dir / "execution_scope.json",
        "cluster_status": run_dir / "clustering/status.json", "cluster_summary": run_dir / "clustering/summary.json",
        "cluster_diagnostics": run_dir / "clustering/diagnostics.json",
        "downstream_preflight": run_dir / "preflight/downstream_validation.json",
        "downstream_summary": run_dir / "downstream_summary.json", "checkpoint": ROOT / "reproduction/checkpoint191.json",
    }
    raw = {name: read_json(path, warnings) for name, path in inputs.items()}
    state, checkpoint = mapping(raw["pipeline_state"]), mapping(raw["checkpoint"])
    report_title = "Loki 单簇试跑实验报告" if single else "Loki 全流程复现实验报告"
    limits_zh, limits_en = list(LIMITS_ZH), list(LIMITS_EN)
    historical_jobs = []
    if single:
        limits_zh[3] = "当前仅保留 cluster{:02d} 的单簇试跑；该簇完成即停止。批量进化、4000项下游评估和40项微调已按用户要求取消。".format(scope.get("cluster", 0))
        limits_zh[-1] = "VAE与40簇聚类仅作为历史输入证据保留；当前单簇试跑不能称为整条论文pipeline复现完成。"
        limits_en[3] = "Only the selected single cluster remains active; stop when it finishes. Batch evolution, 4000 evaluations and 40 fine-tunes were cancelled by the user."
        limits_en[-1] = "VAE and clustering are historical input evidence. This single-cluster trial is not a completed full-paper reproduction."
        obsolete_eta = supersede_batch_eta(run_dir, scope, warnings)
        inputs["performance_estimate"] = run_dir / "performance_estimate.json"
        raw["performance_estimate"] = obsolete_eta
        historical_jobs = [{"job_id": name, "status": job.get("status"), "stage": job.get("stage"),
                            "completed_training_steps": mapping(job.get("training_progress")).get("completed_training_steps"),
                            "log": job.get("log")}
                           for name, job in mapping(state.get("jobs")).items()
                           if job.get("status") == "stopped_by_user"]
    model_dir = Path(checkpoint.get("run_directory", ROOT / "vae/checkpoints/unknown"))
    metrics_path = model_dir / "epoch_metrics.jsonl"
    rows = []
    if metrics_path.is_file():
        for i, line in enumerate(metrics_path.read_text().splitlines()):
            try:
                rows.append(json.loads(line))
            except ValueError:
                warnings.append("epoch_metrics.jsonl 第 {} 行尚不可读".format(i + 1))
    counts, cluster_metrics = collect_cluster_metrics(raw["cluster_summary"], raw["cluster_status"])
    diagnostics = mapping(raw["cluster_diagnostics"])
    diagnostics_valid = diagnostics.get("completed") is True
    if diagnostics_valid and diagnostics.get("clustering_fingerprint") != mapping(raw["cluster_summary"]).get("fingerprint"):
        diagnostics_valid = False
        warnings.append("聚类诊断 fingerprint 与当前聚类 summary 不一致，未将该诊断作为当前实测结果。")
    if diagnostics and not diagnostics_valid and diagnostics.get("status") == "failed":
        warnings.append("聚类诊断失败：" + str(diagnostics.get("error", "unknown error")))
    interpretation = cluster_interpretation(diagnostics) if diagnostics_valid else {"zh": [], "en": []}
    progress = stage_progress(state, raw["downstream_summary"], raw["cluster_status"], raw["cluster_summary"], scope)
    if single:
        reward_records, reward_curves, selected_measured, selected_job = selected_cluster_evidence(run_dir, state, scope, warnings)
        selected_identifier = scope.get("selected_job", "evolution_cluster_00")
        selected_state = dict(state, jobs={selected_identifier: dict(selected_job, training_progress=selected_measured)})
        active = active_progress(selected_state)
    else:
        reward_records, reward_curves = reward_evidence(raw["downstream_summary"])
        active = active_progress(state)
    preflight = mapping(raw["downstream_preflight"])
    preflight_checks = [item for item in preflight.get("checks", []) if isinstance(item, dict)]
    task_comparison, agent_comparison = ([], []) if single else task_aggregation(raw["downstream_summary"], raw["protocol"])
    generated = time.time()
    local_time = dt.datetime.fromtimestamp(generated, dt.timezone(dt.timedelta(hours=-7)))
    stamp = local_time.strftime("%Y-%m-%d %H:%M:%S America/Phoenix (UTC-07:00)")
    verification = mapping(checkpoint.get("verification"))
    selected = mapping(checkpoint.get("epoch191_metrics"))
    validation = mapping(selected.get("validation"))
    chinese = font_setup()
    summary = {"schema": "loki-reproduction-report-v1", "generated_unix": generated, "generated_local": stamp,
               "report_title": report_title, "execution_scope": scope,
               "scope_mode": "single_cluster" if single else "full_pipeline",
               "historical_stopped_jobs": historical_jobs,
               "selected_cluster_progress": selected_measured if single else None,
               "full_batch_eta_enabled": False if single else None,
               "run_dir": str(run_dir), "pipeline_status": state.get("status", "pending"),
               "current_stage": state.get("stage"), "progress": progress,
               "active_jobs": active,
               "downstream_preflight": {"complete": preflight.get("complete"),
                   "passed": sum(item.get("passed") is True for item in preflight_checks),
                   "checks": len(preflight_checks), "formal_training_results": False},
               "checkpoint_epoch": checkpoint.get("selected_human_epoch"), "checkpoint_verification": verification,
               "vae_validation_at_selected_epoch": validation, "clustering": cluster_metrics,
               "cluster_counts": dict(counts), "reward_records": reward_records,
               "task_aggregation": task_comparison, "complete_five_seed_agent_aggregation": agent_comparison,
               "primary_aggregation": "Selected single-cluster actual training reward only; no downstream evaluation" if single else "All five completed seed rewards averaged per agent; then task top-10 mean",
               "legacy_aggregation": None if single else "Top three of five completed seed rewards averaged per agent; legacy comparison only, selection-biased",
               "cluster_diagnostics": {"completed": diagnostics_valid, "status": diagnostics.get("status", "not_started"),
                   "fingerprint": diagnostics.get("fingerprint"), "silhouette": diagnostics.get("silhouette"),
                   "full_data_metrics": diagnostics.get("full_data_metrics"),
                   "cluster_distribution": diagnostics.get("cluster_distribution"), "pca": diagnostics.get("pca"),
                   "interpretation": interpretation["zh"]},
               "reward_curve_sources": [curve["source"] for curve in reward_curves],
               "reward_evidence_available": bool(reward_records or reward_curves),
               "limitations": limits_zh, "warnings": warnings,
               "sources": {name: {"path": str(path), "exists": path.is_file()} for name, path in inputs.items()},
               "epoch_metrics_path": str(metrics_path), "pdf_chinese_font_available": chinese}
    blocks = ["<h1>" + report_title + "</h1>", "<p class='muted'>生成时间：" + html.escape(stamp) + "</p>",
              "<p>当前总体状态：<strong>" + html.escape(status_name(state.get("status", "pending"))) +
              "</strong>；当前阶段：" + html.escape(display(state.get("stage"))) +
              ("。当前仅训练选定 cluster{:02d}，完成即停；下游评估与微调已取消，旧整批ETA已失效。VAE和聚类保留为历史证据。</p>".format(scope.get("cluster", 0)) if single else "。下方只报告已落盘的证据；空缺项表示尚无实测数据。</p>"),
              "<h2>流程进度</h2>", html_table(["阶段", "状态", "已完成", "计划总数", "运行中", "失败"],
                  [[x["label"], x["status_zh"], x["completed"], x["total"], x["running"], x["failed"]] for x in progress]),
              "<p class='muted'>聚类行的阶段状态与簇分布分别读取；任务计数尚无记录时显示 0，不代表已完成 40 簇。</p>",
              "<h2>191 epoch VAE 与权重证据" + ("（历史输入）" if single else "") + "</h2>", html_table(["项目", "证据"], [
                  ["所选 epoch", checkpoint.get("selected_human_epoch")],
                  ["与 step 21010 的 tensor 精确相同", verification.get("model_equals_step_21010")],
                  ["逐 tensor 核对数量", verification.get("tensor_count")],
                  ["验证重建损失", validation.get("reconstruction")],
                  ["encoder 提取一致", verification.get("encoder_equals_extraction_from_epoch191_model")],
                  ["decoder 提取一致", verification.get("decoder_equals_extraction_from_epoch191_model")],
                  ["数据 SHA-256（训练记录）", mapping(checkpoint.get("data")).get("sha256")]]),
              html_table(["权重", "原始路径", "SHA-256"], [[name, item.get("path"), item.get("sha256")]
                  for name, item in mapping(checkpoint.get("artifacts")).items()])]
    if active:
        blocks[6:6] = ["<h3>当前运行任务的实测进度</h3>", html_table(
            ["任务", "阶段", "子阶段", "已处理", "计划", "单位", "局部均奖（非最终）"],
            [[item["job_id"], item["stage"], item["stage_detail"], item["completed_units"],
              item["planned_units"], item["unit"], item["mean_reward_partial"]] for item in active])]
    if preflight_checks:
        blocks[6:6] = ["<h3>下游接口预检（与正式结果隔离）</h3>",
                   "<p>预检完成状态：{}；通过 {} / {}。预检中的短预算更新和 synthetic_fixture 只验证接口、恢复与任务清单，不计入 40 簇正式进化或下游奖励。</p>".format(
                       html.escape(display(preflight.get("complete"))), sum(item.get("passed") is True for item in preflight_checks), len(preflight_checks)),
                   html_table(["预检项", "通过", "合成接口 fixture", "日志 / 证据"],
                              [[item.get("name"), item.get("passed"), item.get("synthetic_fixture", False),
                                item.get("log", item.get("fixture"))] for item in preflight_checks])]
    if single and historical_jobs:
        insert_at = next((i for i, item in enumerate(blocks) if item.startswith("<h2>191 epoch")), len(blocks))
        blocks[insert_at:insert_at] = ["<h3>已停止任务（历史，不计为失败或本次试跑）</h3>",
            html_table(["历史任务", "状态", "已保存环境步数"],
                       [[item["job_id"], status_name(item["status"]), item["completed_training_steps"]] for item in historical_jobs])]
    handle, temporary_name = tempfile.mkstemp(prefix=".report.", suffix=".pdf", dir=str(run_dir))
    os.close(handle)
    temporary_pdf = Path(temporary_name)
    try:
        with PdfPages(str(temporary_pdf)) as pdf:
            pdf.infodict()["Title"] = report_title if chinese else "Loki single-cluster trial" if single else "Loki reproduction report"
            overview = [("更新时间：" if chinese else "Updated: ") + stamp,
                        ("运行目录：" if chinese else "Run: ") + str(run_dir),
                        ("总体状态：" if chinese else "Pipeline status: ") +
                        (status_name(state.get("status", "pending")) if chinese else str(state.get("status", "pending"))), ""]
            progress_template = "{}：{} | 已完成 {} / 计划 {} | 运行中 {} | 失败 {}" if chinese else "{}: {} | completed {} / planned {} | running {} | failed {}"
            overview += [progress_template.format(
                item["label"] if chinese else item["stage"], item["status_zh"] if chinese else item["status"],
                item["completed"], item["total"], item["running"], item["failed"]) for item in progress]
            overview += ["", ("VAE 所选 epoch：" if chinese else "VAE selected epoch: ") + str(checkpoint.get("selected_human_epoch")),
                         ("与 epoch 191 / step 21010 逐 tensor 精确一致：" if chinese else "Exact tensor equality to epoch-191 step 21010: ") + str(verification.get("model_equals_step_21010")),
                         ("核对 tensor 数量：" if chinese else "Tensor count: ") + str(verification.get("tensor_count")),
                         ("验证重建损失：" if chinese else "Validation reconstruction loss: ") + display(validation.get("reconstruction")), ""]
            overview += limits_zh if chinese else limits_en
            if single:
                overview += ["", "Selected job: " + str(scope.get("selected_job")),
                             "Stop after selected job: True; evaluation: cancelled; fine-tuning: cancelled.",
                             "Former full-batch ETA: obsolete / superseded; no batch completion estimate is displayed."]
                overview += ["Historical, stopped by user (not failures): " + item["job_id"] for item in historical_jobs]
            if preflight_checks:
                overview += ["", "Downstream preflight: {} / {} checks passed; excluded from formal rewards.".format(
                    sum(item.get("passed") is True for item in preflight_checks), len(preflight_checks))]
            if active:
                overview += ["", "Active measured progress:"] + ["{}: {} / {} {} ({})".format(
                    item["job_id"], display(item["completed_units"]), display(item["planned_units"]),
                    item["unit"], display(item["stage_detail"])) for item in active]
            text_pages(pdf, report_title if chinese else "Loki single-cluster trial" if single else "Loki reproduction report", overview, chinese)
            if rows:
                fig, ax = plt.subplots(figsize=(10, 5))
                train = [r for r in rows if number(mapping(r.get("train")).get("reconstruction"))]
                valid = [r for r in rows if number(mapping(r.get("validation")).get("reconstruction"))]
                ax.plot([r.get("executed_epoch", r.get("segment_epoch")) for r in train], [r["train"]["reconstruction"] for r in train], alpha=.75, label="Train reconstruction")
                ax.plot([r.get("executed_epoch", r.get("segment_epoch")) for r in valid], [r["validation"]["reconstruction"] for r in valid], "o-", markersize=3, label="Validation reconstruction")
                if number(validation.get("reconstruction")):
                    ax.scatter([191], [validation["reconstruction"]], color="#d55e00", s=80, zorder=5, label="Selected epoch 191")
                ax.set(xlabel="Epoch", ylabel="Reconstruction loss", title="VAE training and validation (existing 500-epoch run)")
                all_losses = [r["train"]["reconstruction"] for r in train] + [r["validation"]["reconstruction"] for r in valid]
                if all_losses and all(value > 0 for value in all_losses):
                    ax.set_yscale("log")
                ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
                blocks += ["<h3>原训练损失曲线</h3><p>曲线来自原始 epoch_metrics.jsonl；验证按已有检查频率绘制，未插值为每 epoch 实测。</p>", "<img alt='VAE loss curve' src='" + figure_data(fig) + "'>"]
                pdf.savefig(fig); plt.close(fig)
            recon = mapping(checkpoint.get("reconstruction_audit"))
            blocks += ["<h3>已有 10 样本重建检查</h3>", html_table(["样本数", "有效", "无效", "XML 全部编译", "roundtrip 最大误差"], [[recon.get("samples"), recon.get("valid_outputs"), recon.get("invalid_outputs"), recon.get("all_xml_compilation_passed"), recon.get("official_roundtrip_encoded_mask_max_abs_error")]])]
            gallery = Path(recon.get("gallery") or "__missing__")
            if gallery.is_file() and gallery.stat().st_size < 30 * 1024 * 1024:
                image_data = base64.b64encode(gallery.read_bytes()).decode("ascii")
                blocks.append("<img alt='Ten reconstruction comparisons' src='data:image/png;base64," + image_data + "'>")
                fig, ax = plt.subplots(figsize=(8.27, 11.69)); ax.imshow(plt.imread(str(gallery))); ax.axis("off")
                ax.set_title("Existing validation reconstruction gallery: {}/{} valid".format(recon.get("valid_outputs"), recon.get("samples")))
                fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
            blocks += ["<h2>聚类结果" + ("（历史输入，40簇）" if single else "") + "</h2>", html_table(["指标", "已记录值"], list(cluster_metrics.items()))]
            if counts and not diagnostics_valid:
                fig, ax = plt.subplots(figsize=(11, 4.5)); ax.bar(range(len(counts)), [value for _, value in counts], color="#0072b2")
                ax.set_xticks(range(len(counts))); ax.set_xticklabels([label for label, _ in counts], fontsize=8)
                ax.set(xlabel="Cluster", ylabel="Assigned samples", title="Observed cluster membership counts")
                ax.grid(axis="y", alpha=.2); fig.tight_layout()
                blocks.append("<img alt='Cluster membership counts' src='" + figure_data(fig) + "'>")
                pdf.savefig(fig); plt.close(fig)
            else:
                if not counts:
                    blocks.append("<p>尚未发现已落盘的簇计数，暂不展示簇分布或聚类质量结论。</p>")
            blocks.append("<h3>原空间质量诊断与形态审阅</h3>")
            if diagnostics_valid:
                silhouette = mapping(diagnostics.get("silhouette"))
                population = mapping(diagnostics.get("full_data_metrics"))
                distribution = mapping(diagnostics.get("cluster_distribution"))
                projection = mapping(diagnostics.get("pca"))
                diagnostic_rows = [
                    ["Silhouette（均匀无放回抽样，seed 0）", silhouette.get("value")],
                    ["Silhouette 样本数 / 完整样本数", "{} / {}；is_subset={}".format(silhouette.get("sample_count"), diagnostics.get("samples"), silhouette.get("is_subset"))],
                    ["Calinski–Harabasz（完整原始潜空间）", population.get("calinski_harabasz")],
                    ["Davies–Bouldin（完整原始潜空间）", population.get("davies_bouldin")],
                    ["簇大小 CV（总体标准差 / 均值）", distribution.get("coefficient_of_variation_population")],
                    ["簇分布 entropy / log(K)", distribution.get("normalized_entropy")],
                    ["PCA 固定抽样数", projection.get("sample_count")],
                    ["PCA 前两轴解释方差比例", projection.get("explained_variance_ratio")],
                    ["诊断 fingerprint", diagnostics.get("fingerprint")]]
                blocks += [html_table(["诊断项目", "实测值"], diagnostic_rows),
                           "<p>质量指标使用未标准化的原始 352 维潜变量与原始标签；PCA 仅用于固定抽样的二维展示，中心标记为原 KMeans 中心投影。上述指标不代表控制奖励或下游泛化效果。</p>",
                           "<h4>当前实测值的解读</h4><ul>" + "".join("<li>" + html.escape(line) + "</li>" for line in interpretation["zh"]) + "</ul>"]
                text_pages(pdf, "聚类质量诊断" if chinese else "Original-space cluster diagnostics",
                           (["{}: {}".format(label, display(value)) for label, value in diagnostic_rows] if chinese else
                           ["Silhouette (seed-0 uniform subset): " + display(silhouette),
                            "Full original-space metrics: " + display(population),
                            "Cluster distribution: " + display(distribution),
                            "PCA explained variance ratios: " + display(projection.get("explained_variance_ratio")),
                            "PCA is visualization only; original labels and space are unchanged."]) +
                           [""] + interpretation["zh" if chinese else "en"], chinese)
                for name in ["cluster_sizes", "sequence_length_heatmap", "pca_projection", "quality_metrics"]:
                    item = mapping(mapping(diagnostics.get("plots")).get(name))
                    plot = run_dir / "clustering" / str(item.get("path", "__missing__"))
                    if not plot.is_file() or hashlib.sha256(plot.read_bytes()).hexdigest() != item.get("sha256"):
                        warnings.append("聚类诊断图缺失或校验失败：" + str(plot))
                        continue
                    caption = str(item.get("caption", name))
                    blocks.append("<p>" + html.escape(caption) + "</p><img alt='" + html.escape(name) +
                                  "' src='data:image/png;base64," + base64.b64encode(plot.read_bytes()).decode("ascii") + "'>")
                    fig, ax = plt.subplots(figsize=(11.69, 8.27)); ax.imshow(plt.imread(str(plot))); ax.axis("off")
                    ax.set_title(caption if chinese else name, fontsize=10)
                    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
                examples = mapping(diagnostics.get("nearest_center_examples"))
                review_rows, review_lines = [], []
                for label, items in examples.items():
                    for item in items:
                        review_rows.append([label, item.get("sample_key"), item.get("row_index"),
                                            item.get("distance_to_assigned_original_center"), item.get("sequence_length")])
                    review_lines.append("cluster {}: {}".format(label, "; ".join("key={} d={:.6g} len={}".format(
                        item["sample_key"], item["distance_to_assigned_original_center"], item["sequence_length"]) for item in items)))
                blocks += ["<h4>每簇距原中心最近的三个已分配样本</h4>",
                           "<p>仅用于人工审阅；未修改标签、原始样本或聚类中心。</p>",
                           html_table(["簇", "原始 key", "原始行号", "到原中心的欧氏距离", "序列长度"], review_rows)]
                text_pages(pdf, "最近中心样本审阅索引" if chinese else "Nearest-center review samples", review_lines, chinese)
            elif diagnostics:
                blocks.append("<p>诊断未成功完成，未展示其指标。记录状态：" + html.escape(display(diagnostics.get("status"))) +
                              "；错误：" + html.escape(display(diagnostics.get("error"))) + "。</p>")
            else:
                blocks.append("<p>诊断尚未生成；完整聚类完成后才计算，不以进行中的结果替代。</p>")
            text_pages(pdf, "聚类与下游阶段" if chinese else "Clustering and downstream stages",
                       ["Clustering: " + display(cluster_metrics), ""] +
                       ["{}: {} ({}/{})".format(x["stage"], x["status"], x["completed"], x["total"]) for x in progress] +
                       ["", "Actual numeric RL reward records: {}".format(len(reward_records)),
                        "Reward curves found: {}".format(len(reward_curves)),
                        "No reward measurement is inferred for incomplete or missing jobs."], chinese)
            if single:
                blocks += ["<h2>cluster{:02d} 实际训练奖励</h2>".format(scope.get("cluster", 0)),
                           "<p>仅展示选定单簇实际记录的平地训练奖励。运行中为局部结果；完成后仍属于训练奖励，不是独立下游评估。下游评估和微调已取消，已停止五簇的旧曲线不纳入本图。</p>"]
            else:
                blocks.append("<h2>实际奖励与评估结果</h2>")
                blocks += ["<h3>下游任务：完整五种子主指标与原脚本对照</h3>",
                           "<p>主指标先对每个 agent 的完整五个种子取均值，再形成任务 top-10 均值。legacy 栏按原脚本先将每个 seed 的最后 100 episode 均奖作 int 截断，再从完整五个 seed 中选最高三个求均值；它含有选择偏差，仅供原脚本对照，不能替代主指标。只有五个种子均完成的 agent 才纳入，两种任务 top-10 指标还要求至少十个这样的 agent；缺失值显示“待完成”。</p>",
                           html_table(["任务", "五种子齐全 agent 数", "All-5 top-10 均值（主指标）", "Legacy best-3/5 top-10 均值（对照）"],
                                      [[row["task"], row["agents_with_all_five_seeds"],
                                        row["all5_top10_mean_reward"] if row["all5_top10_mean_reward"] is not None else "待完成",
                                        row["legacy_best3_top10_mean"] if row["legacy_best3_top10_mean"] is not None else "待完成"] for row in task_comparison])]
                comparison_lines = ["Primary: mean over all five completed seeds per agent, then task top-10 mean.",
                                    "Legacy: int-truncate each seed's last-100-episode mean, then best three of five; selection-biased comparison only.",
                                    "Both require all five seeds per agent; task top-10 requires at least ten complete agents.", ""]
                comparison_lines += ["{} | complete agents={} | all5 top10={} | legacy best3 top10={}".format(
                    row["task"], row["agents_with_all_five_seeds"],
                    display(row["all5_top10_mean_reward"]) if row["all5_top10_mean_reward"] is not None else "pending",
                    display(row["legacy_best3_top10_mean"]) if row["legacy_best3_top10_mean"] is not None else "pending") for row in task_comparison]
                text_pages(pdf, "五种子主指标与原脚本对照" if chinese else "All-five-seed primary and legacy comparison", comparison_lines, chinese)
            if agent_comparison:
                blocks += ["<h4>已完成五个种子的 agent 明细</h4>",
                           html_table(["任务", "agent", "All-5 seed 均值（主指标）", "Legacy best-3/5 seed 均值（对照）"],
                                      [[row["task"], row["elite_id"],
                                        row["all5_seed_mean"] if row["all5_seed_mean"] is not None else "待完成",
                                        row["legacy_best3_seed_mean"] if row["legacy_best3_seed_mean"] is not None else "待完成"] for row in agent_comparison])]
            if reward_records:
                blocks.append("<p>mean_reward 仅在选定任务确认完成后记录；partial_reward 为该单簇运行中的局部训练均奖。未纳入已停止簇的旧奖励。</p>" if single else "<p>mean_reward 仅在上游摘要确认完整训练后记录；partial_reward 为未完成运行的局部实测值。top10_mean_reward 的完整五种子要求沿用原始摘要，不补齐缺失运行。</p>")
                reward_rows = [[item.get("stage"), item.get("cluster", item.get("cluster_id", item.get("elite_id"))), item.get("task"), item.get("seed"), item.get("status"), item.get("agents_with_all_five_seeds"), item["measurements"], item["source"]] for item in reward_records]
                blocks.append(html_table(["阶段", "簇 / agent", "任务", "种子", "状态", "五种子完成 agent 数", "实测指标", "JSON 出处"], reward_rows))
                reward_lines = [json.dumps(item, ensure_ascii=not chinese) for item in reward_records[:100]]
                reward_lines.insert(0, "PDF shows the first {} of {} numeric records; report.html and summary.json retain the full table.".format(min(100, len(reward_records)), len(reward_records)))
                text_pages(pdf, "已记录奖励摘要" if chinese else "Observed reward measurements", reward_lines, chinese)
            elif not reward_curves:
                blocks.append("<p>尚无可识别的数值奖励记录。未将未完成任务、配置预算或论文结果当成本次实测奖励。</p>")
            for curve in reward_curves:
                fig, ax = plt.subplots(figsize=(10, 4)); ax.plot(curve["x"], curve["values"], linewidth=1.2, color="#009e73")
                ax.set(xlabel="Recorded sample index (source order)", ylabel="Recorded reward / return", title=textwrap.shorten(curve["source"], 110, placeholder="…"))
                ax.grid(alpha=.2); fig.tight_layout()
                blocks.append("<p class='muted'>原始序列：" + html.escape(curve["source"]) + "</p><img alt='Observed reward curve' src='" + figure_data(fig) + "'>")
                pdf.savefig(fig); plt.close(fig)
            blocks += ["<h2>限制与实验偏离</h2><ul>" + "".join("<li>" + html.escape(item) + "</li>" for item in limits_zh) + "</ul>",
                       "<h2>原始文件、配置、命令与状态出处</h2><p>以下内容直接读取落盘 JSON。字段未出现时保持缺失，不替运行过程补造结果。</p>"]
            provenance_lines = ["Run directory: " + str(run_dir), "Epoch metrics: " + str(metrics_path)]
            command_rows = [(name, mapping(job).get("command"), mapping(job).get("cwd"))
                            for name, job in mapping(state.get("jobs")).items() if mapping(job).get("command")
                            and (not single or name == scope.get("selected_job") or mapping(job).get("stage") in ("clustering", "cluster_diagnostics"))]
            if command_rows:
                blocks += ["<h3>已记录的执行命令（最多展示 12 条，完整来源见 pipeline_state.json）</h3>",
                           html_table(["任务", "工作目录", "argv（保留参数边界）"],
                                      [[name, cwd, command] for name, command, cwd in command_rows[:12]])]
                provenance_lines += ["", "Recorded command argv (first 12; full source: pipeline_state.json):"]
                for name, command, cwd in command_rows[:12]:
                    provenance_lines += [name + " | cwd=" + str(cwd), json.dumps(command, ensure_ascii=not chinese)]
            for name, path in inputs.items():
                source_text = json.dumps(raw[name], ensure_ascii=False, indent=2)
                if len(source_text) > 200000:
                    source_text = source_text[:200000] + "\n[报告内截断长 JSON；完整文件路径见上方。]"
                blocks.append("<details><summary>" + html.escape(name + " — " + str(path)) + "</summary><pre>" + html.escape(source_text) + "</pre></details>")
                provenance_lines.append(name + ": " + str(path) + (" [present]" if path.is_file() else " [not yet present]"))
            for name, item in mapping(checkpoint.get("artifacts")).items():
                provenance_lines += [name + ": " + str(item.get("path")), "SHA-256: " + str(item.get("sha256"))]
            text_pages(pdf, "原始证据与文件路径" if chinese else "Evidence and source paths", provenance_lines, chinese)
        os.replace(str(temporary_pdf), str(run_dir / "report.pdf"))
    except BaseException:
        temporary_pdf.unlink(missing_ok=True)
        raise
    if warnings:
        blocks.append("<h2>读取提示</h2><ul>" + "".join("<li>" + html.escape(item) + "</li>" for item in warnings) + "</ul>")
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>""" + report_title + """</title><style>
body{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;color:#182333;background:#eef2f6;margin:0;line-height:1.65}main{max-width:1180px;margin:30px auto;background:#fff;padding:38px;border-radius:12px}h1{margin-top:0}h2{margin-top:2.1em;border-bottom:1px solid #dce3eb;padding-bottom:.3em}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0;display:block;overflow-x:auto}td,th{text-align:left;border-bottom:1px solid #e3e8ee;padding:10px;vertical-align:top;overflow-wrap:anywhere}th{background:#f4f7fa}img{width:100%;height:auto;margin:15px 0}.muted{color:#5f6e7f;font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f9;padding:18px;font-size:12px}details{margin:12px 0}summary{cursor:pointer;overflow-wrap:anywhere}@media print{body{background:white}main{padding:0;margin:0}details{display:block}}
</style><main>""" + "\n".join(blocks) + "</main></html>"
    atomic_bytes(run_dir / "report.html", document.encode("utf-8"))
    atomic_bytes(run_dir / "summary.json", (json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({"report_html": str(run_dir / "report.html"), "report_pdf": str(run_dir / "report.pdf"),
                      "summary": str(run_dir / "summary.json"), "progress": progress}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_dir.is_absolute():
        parser.error("--run-dir must be an absolute path")
    generate(args.run_dir)


if __name__ == "__main__":
    main()

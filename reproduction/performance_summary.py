"""Refresh local performance evidence and explicit remaining-time scenarios.

Only completed PPO steps per wall second determine evolution throughput. GPU
utilization and operator microbenchmarks are descriptive, never ETA inputs.
This module starts no training processes and imports no GPU libraries.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time


WINDOWS = [
    ("baseline2", "20261114_baseline2_window", 2, "2 并行基线"),
    ("parallel4", "20261114_parallel4_window", 4, "4 并行；新增任务处于早期"),
    ("parallel6", "20261114_parallel6_window", 6, "6 并行联合优化；4 个原任务与 2 个同步优化新任务混合"),
]
DEFAULT_TASKS = ["obstacle", "many_obstacle", "bump", "patrol", "incline",
                 "push_box_incline", "manipulation_ball", "exploration"]
DONE = {"completed", "complete", "done", "success", "succeeded"}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mapping(value):
    return value if isinstance(value, dict) else {}


def nonnegative(value, default=0):
    return max(0, value) if finite(value) else default


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix="." + path.name + ".",
                                     dir=str(path.parent), delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(str(temporary), str(path))


def generate_estimate(run_dir, state=None, protocol=None, write=True):
    run = Path(run_dir).resolve()
    # A user scope cancellation must never regenerate the former batch ETA,
    # even if this unfinished helper is invoked independently of report.py.
    scope_path = run / "execution_scope.json"
    if scope_path.is_file():
        scope = json.loads(scope_path.read_text())
        if isinstance(scope, dict) and scope.get("mode") == "single_cluster":
            path = run / "performance_estimate.json"
            previous = json.loads(path.read_text()) if path.is_file() else {}
            if previous.get("obsolete") is True and previous.get("status") == "superseded":
                return previous
            value = {"format": "loki_performance_estimate_scope_status_v1", "status": "superseded",
                     "obsolete": True, "full_batch_eta_enabled": False, "execution_scope": scope,
                     "superseded_unix": time.time(),
                     "reason": "用户取消整批复现；当前单簇试跑不生成原40簇/4000评估/40微调ETA。"}
            if previous:
                value["historical_estimate"] = previous
            if write:
                atomic_json(path, value)
            return value
    sources, warnings = {}, []

    def read(relative):
        path = run / relative
        evidence = {"path": str(path), "exists": path.is_file()}
        sources[str(relative)] = evidence
        try:
            raw = path.read_bytes()
            evidence.update(bytes=len(raw), mtime_unix=path.stat().st_mtime,
                            sha256=hashlib.sha256(raw).hexdigest())
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            warnings.append("无法读取 {}：{}".format(relative, error))
            return {}

    state = mapping(state) if state is not None else read("pipeline_state.json")
    protocol = mapping(protocol) if protocol is not None else read("protocol.json")
    settings = read("runtime_settings.json") or mapping(state.get("runtime_settings"))
    resource_protocol = mapping(protocol.get("resources"))
    maximum = int(nonnegative(settings.get("max_concurrent_jobs"),
                             nonnegative(state.get("effective_max_concurrent_jobs"),
                                         resource_protocol.get("initial_concurrent_rl_jobs", 2))))
    stage_limits, group_limits = mapping(settings.get("stage_limits")), mapping(settings.get("group_limits"))
    evolution_slots = min(maximum, int(nonnegative(stage_limits.get("evolution"), maximum)))
    adaptation_slots = min(maximum, int(nonnegative(stage_limits.get("adaptation"), maximum)))
    evaluation_slots = min(adaptation_slots, int(nonnegative(group_limits.get("evaluation"), adaptation_slots)))
    finetune_slots = min(adaptation_slots, int(nonnegative(group_limits.get("finetune"), adaptation_slots)))
    resources = {"physical_gpu": resource_protocol.get("physical_gpu", 1),
                 "max_concurrent_jobs": maximum, "evolution_slots": evolution_slots,
                 "adaptation_total_slots": adaptation_slots,
                 "cpu_evaluation_slots": evaluation_slots, "gpu_finetune_slots": finetune_slots,
                 "branch_caps_fit_adaptation_limit": evaluation_slots + finetune_slots <= adaptation_slots,
                 "runtime_settings": settings}

    window_rows = []
    for identifier, directory, concurrency, note in WINDOWS:
        relative = "performance/{}/summary.json".format(directory)
        raw = read(relative)
        rate = raw.get("aggregate_completed_training_steps_per_second")
        valid = finite(rate) and rate > 0 and nonnegative(raw.get("elapsed_seconds")) >= 60
        window_rows.append({"id": identifier, "source": str(run / relative),
                            "status": "measured" if valid else "pending",
                            "label_zh": note, "concurrency": concurrency,
                            "steps_per_second": rate if valid else None,
                            "seconds": raw.get("elapsed_seconds"),
                            "sample_count": raw.get("sample_count"),
                            "finished_unix": raw.get("finished_unix"),
                            "observed_job_count": raw.get("active_job_count"),
                            "gpu_utilization_mean_percent": mapping(mapping(raw.get("gpu")).get("utilization_percent")).get("mean"),
                            "gpu_memory_peak_mib": mapping(mapping(raw.get("gpu")).get("memory_used_mib")).get("max"),
                            "configuration_is_joint_change": identifier == "parallel6",
                            "measurement_limit": raw.get("measurement_limit")})
    baseline = next((row["steps_per_second"] for row in window_rows
                     if row["id"] == "baseline2" and row["status"] == "measured"), None)
    for row in window_rows:
        row["observed_ratio_to_baseline2"] = (row["steps_per_second"] / baseline
                                                if baseline and row["steps_per_second"] else None)
    measured = [row for row in window_rows if row["status"] == "measured"]
    matching = [row for row in measured if row["concurrency"] == evolution_slots]
    # Until an actual six-job window exists, keep the last observed rate; do
    # not multiply four-job throughput by 6/4 merely because admission changed.
    candidates = matching or measured
    selected = max(candidates, key=lambda row: nonnegative(row.get("finished_unix")), default=None)

    cpu2_relative = "performance/20261114/cpu_stage_budget/summary.json"
    cpu16_relative = "performance/20261114/cpu_stage_budget_parallel16/summary.json"
    cpu2, cpu16 = read(cpu2_relative), read(cpu16_relative)
    pool = read("performance/20261114/cpu_stage_budget_parallel16/pool_throughput.json")
    task_names = mapping(protocol.get("evaluation")).get("tasks") or list(DEFAULT_TASKS)

    def complete_cpu_pilot(value):
        tasks = {item.get("task"): item for item in value.get("tasks", []) if isinstance(item, dict)}
        return value.get("complete") is True and all(
            name in tasks and finite(tasks[name].get("steady_steps_per_second_min"))
            and tasks[name]["steady_steps_per_second_min"] > 0
            and finite(tasks[name].get("steady_steps_per_second_max"))
            and tasks[name]["steady_steps_per_second_max"] > 0 for name in task_names)

    cpu = cpu16 if complete_cpu_pilot(cpu16) else cpu2 if complete_cpu_pilot(cpu2) else {}
    cpu_source = str(run / (cpu16_relative if cpu is cpu16 else cpu2_relative)) if cpu else None
    task_pilots = {item["task"]: item for item in cpu.get("tasks", []) if isinstance(item, dict)}
    evaluation_protocol = mapping(protocol.get("evaluation"))
    seed_count = len(evaluation_protocol.get("seeds") or [0, 1, 2, 3, 4])
    jobs_per_task = int(nonnegative(evaluation_protocol.get("agents"), 100)) * seed_count
    evo_protocol, ft_protocol = mapping(protocol.get("evolution")), mapping(protocol.get("finetune"))
    steps_per_iteration = int(nonnegative(evo_protocol.get("ppo_num_envs"), 32)) * int(
        nonnegative(evo_protocol.get("ppo_timesteps"), 2560))
    if steps_per_iteration <= 0:
        raise ValueError("PPO rollout size must be positive")
    iterations_per_evolution = int(nonnegative(evo_protocol.get("max_state_action_pairs_per_cluster"), 100000000)) // steps_per_iteration
    iterations_per_ft = int(nonnegative(ft_protocol.get("max_state_action_pairs_per_job"), 100000000)) // steps_per_iteration
    evolution_total = int(nonnegative(evo_protocol.get("clusters"), 40)) * iterations_per_evolution * steps_per_iteration
    ft_jobs = int(nonnegative(ft_protocol.get("planned_jobs"), 40))
    ft_total = ft_jobs * iterations_per_ft * steps_per_iteration
    stage_done = {"evolution": 0, "evaluation": 0, "finetune": 0}
    jobs_started = {"evolution": 0, "evaluation": 0, "finetune": 0}
    task_done = {name: {"steps": 0, "started_jobs": 0, "completed_jobs": 0} for name in task_names}
    for identifier, value in mapping(state.get("jobs")).items():
        job = mapping(value)
        stage = job.get("stage")
        if stage not in stage_done:
            continue
        jobs_started[stage] += 1
        progress = mapping(job.get("training_progress"))
        if job.get("output_dir"):
            fresh = read(str(Path(job["output_dir"]) / "training_progress.json"))
            if fresh:
                progress = fresh
        if stage == "evolution":
            target = iterations_per_evolution * steps_per_iteration
        elif stage == "finetune":
            target = iterations_per_ft * steps_per_iteration
        else:
            target = mapping(job.get("budget")).get("actual_training_steps", 0)
        completed = nonnegative(progress.get("completed_training_steps"))
        if job.get("status") in DONE:
            completed = max(completed, nonnegative(target))
        completed = min(nonnegative(target), completed)
        stage_done[stage] += completed
        if stage == "evaluation":
            task = job.get("task")
            if task not in task_done:
                task = next((name for name in sorted(task_names, key=len, reverse=True)
                             if identifier.startswith("evaluation_" + name + "_")), None)
            if task in task_done:
                task_done[task]["steps"] += completed
                task_done[task]["started_jobs"] += 1
                task_done[task]["completed_jobs"] += job.get("status") in DONE

    progress = {
        "evolution": {"total_steps": evolution_total, "completed_steps": min(evolution_total, stage_done["evolution"]),
                      "remaining_steps": max(0, evolution_total - stage_done["evolution"])},
        "finetune": {"total_steps": ft_total, "completed_steps": min(ft_total, stage_done["finetune"]),
                     "remaining_steps": max(0, ft_total - stage_done["finetune"])},
        "checkpoint_bound": "Persisted completed-training-step counters; in-flight rollout/updates are not counted.",
    }
    for stage in ("evolution", "finetune"):
        progress[stage]["started_jobs"] = jobs_started[stage]

    def days_from_seconds(seconds):
        return [value / 86400 for value in seconds] if seconds is not None else None

    evo_remaining = progress["evolution"]["remaining_steps"]
    rate = selected["steps_per_second"] if selected else None
    margin = .35
    rate_range = [rate * (1 - margin), rate * (1 + margin)] if rate else None
    evo_seconds = ([evo_remaining / rate_range[1], evo_remaining / rate_range[0]]
                   if rate and evolution_slots else [0, 0] if not evo_remaining else None)
    evolution = {"measured_window": selected, "runtime_evolution_slots": evolution_slots,
                 "measurement_matches_runtime_slots": bool(selected and selected["concurrency"] == evolution_slots),
                 "aggregate_steps_per_second": rate, "throughput_scenario_fraction": margin,
                 "throughput_steps_per_second_range": rate_range,
                 "remaining_days_range": days_from_seconds(evo_seconds),
                 "method": "Remaining full-budget PPO steps / measured aggregate steps per second, using throughput +/-35% scenarios; no GPU-percent time conversion."}

    per_task = []
    total_job_hours = [0.0, 0.0]
    evaluation_total_steps = evaluation_completed_steps = 0
    for name in task_names:
        pilot = task_pilots.get(name)
        if not pilot:
            continue
        total_steps = int(pilot["actual_steps_per_formal_job"]) * jobs_per_task
        done = min(total_steps, task_done[name]["steps"])
        remaining_steps = max(0, total_steps - done)
        unstarted = max(0, jobs_per_task - task_done[name]["started_jobs"])
        fastest, slowest = pilot["steady_steps_per_second_max"], pilot["steady_steps_per_second_min"]
        hours = [(remaining_steps / fastest + unstarted * nonnegative(pilot.get("initialization_seconds_min"))) / 3600,
                 (remaining_steps / slowest + unstarted * nonnegative(pilot.get("initialization_seconds_max"))) / 3600]
        total_job_hours = [x + y for x, y in zip(total_job_hours, hours)]
        evaluation_total_steps += total_steps
        evaluation_completed_steps += done
        per_task.append({"task": name, "formal_jobs": jobs_per_task,
                         "completed_jobs": task_done[name]["completed_jobs"],
                         "total_steps": total_steps, "completed_steps": done,
                         "remaining_steps": remaining_steps,
                         "steady_steps_per_second_range": [slowest, fastest],
                         "remaining_job_hours_range": hours,
                         "morphologies_measured": pilot.get("shapes_measured")})
    eval_seconds = ([hours * 3600 / evaluation_slots for hours in total_job_hours]
                    if cpu and evaluation_slots else [0, 0] if per_task and not sum(total_job_hours) else None)
    progress["evaluation"] = {"total_steps": evaluation_total_steps if cpu else None,
                              "completed_steps": evaluation_completed_steps,
                              "remaining_steps": max(0, evaluation_total_steps - evaluation_completed_steps) if cpu else None,
                              "started_jobs": jobs_started["evaluation"]}
    evaluation = {"pilot_source": cpu_source, "pilot_parallel_jobs": cpu.get("parallel_pilot_jobs"),
                  "pilot_complete": bool(cpu), "cpu16_status": "completed" if complete_cpu_pilot(cpu16) else "pending",
                  "cpu16_completed_cases": cpu16.get("completed_cases", 0),
                  "cpu16_planned_cases": cpu16.get("planned_cases", 24),
                  "runtime_slots": evaluation_slots,
                  "pilot_matches_runtime_slots": bool(cpu and cpu.get("parallel_pilot_jobs") == evaluation_slots),
                  "remaining_cpu_job_hours_range": total_job_hours if cpu else None,
                  "remaining_days_range": days_from_seconds(eval_seconds), "per_task": per_task,
                  "cpu2_baseline_total_job_hours_range": [cpu2.get("estimated_total_cpu_job_hours_min"), cpu2.get("estimated_total_cpu_job_hours_max")],
                  "pool_throughput": pool if complete_cpu_pilot(cpu16) else {},
                  "method": "Sum remaining steps / per-task steady rate bounds from completed pilot, plus unstarted initialization; divide task-hours by actual evaluation job slots. Task-hours are not CPU-core-hours.",
                  "limitation": "8 early PPO updates, three morphologies and one seed per task. The 24-case mixed pilot has startup/tail underfill; later locomotion, reset rates and sustained production concurrency can differ. This is not a measured completion time."}

    audit = read("performance/20261114/downstream_readonly_audit.json")
    times = [value for name, values in mapping(audit.get("phase_timings_seconds")).items()
             if "rollout_plus_ppo" in name and isinstance(values, list)
             for value in values if finite(value) and value > 0]
    iteration_seconds = [min(times), max(times)] if times else None
    terrain = [1.0, 2.0]
    remaining_ft_iterations = progress["finetune"]["remaining_steps"] / steps_per_iteration
    ft_seconds = ([remaining_ft_iterations * iteration_seconds[i] * terrain[i] / finetune_slots for i in (0, 1)]
                  if times and finetune_slots else [0, 0] if not remaining_ft_iterations else None)
    finetune = {"formal_jobs": ft_jobs, "runtime_slots": finetune_slots,
                "iterations_per_job": iterations_per_ft,
                "remaining_job_iterations": remaining_ft_iterations,
                "rollout_plus_ppo_seconds_per_iteration_range": iteration_seconds,
                "terrain_overhead_scenario_multipliers": terrain,
                "remaining_days_range": days_from_seconds(ft_seconds),
                "full_finetune_measured": False,
                "source": str(run / "performance/20261114/downstream_readonly_audit.json"),
                "method": "Evolution rollout+PPO timing reference x remaining fine-tune job-iterations / GPU fine-tune slots, with explicit 1-2x terrain overhead scenarios; no full fine-tune benchmark exists."}

    if all(value is not None for value in (evo_seconds, eval_seconds, ft_seconds)):
        total_seconds = [evo_seconds[i] + max(eval_seconds[i], ft_seconds[i]) for i in (0, 1)]
        remaining_days = days_from_seconds(total_seconds)
    else:
        remaining_days = None
    total = {"remaining_days_range": remaining_days,
             "remaining_weeks_range": [value / 7 for value in remaining_days] if remaining_days else None,
             "formula": "evolution_remaining + max(evaluation_remaining, finetune_remaining)",
             "assumption": "Evaluation and fine-tuning overlap after evolution under their separate admission limits. No sum of overlapping branch times.",
             "largest_post_evolution_branch_by_midpoint": "evaluation" if eval_seconds and ft_seconds and sum(eval_seconds) >= sum(ft_seconds) else "finetune" if eval_seconds and ft_seconds else None,
             "is_completion_guarantee_or_confidence_interval": False}
    notes = [
        "4000 项 CPU 独立策略评估才是主要工作量；增大 GPU 进化并行不会同步消除这部分耗时。",
        "进化时间只由已完成 PPO 更新步数 / 窗口墙钟吞吐推算；GPU 利用率只展示资源状态，不换算成剩余时间。",
        "进化吞吐采用 ±35% 情景范围，反映短窗口边界、早期训练、簇差异及后期种群变化；不是统计置信区间，实际可超出。",
        "CPU pilot 的 24 个短 case 完成不等于 4000 项正式评估完成；任务小时包含每任务 32 环境子进程，不是 CPU 核小时。",
        "CPU16 pilot 有初始化和排空期，平均活动 case 数未必为16；总 pilot 吞吐不直接当作长期满负载吞吐。",
        "微调时间依据现有进化的 rollout+PPO 约60–70秒/迭代及1–2倍地形开销情景推测，并非完整微调实测。",
        "6 并行窗口属于4个原任务+2个同步优化任务的联合变化；不得将其收益拆成纯并发增益，算子微测加速比也不用于端到端 ETA。",
        "全流程剩余按进化 + max(CPU评估, GPU微调) 计算；尚未计入长期故障、排队空档或额外分析等待。",
    ]
    if not complete_cpu_pilot(cpu16):
        notes.append("CPU16 采样尚未完成，CPU评估当前使用低并发 pilot 除实际任务槽的线性外推，可能偏乐观；完成后自动替换。")
    if selected and selected["concurrency"] != evolution_slots:
        notes.append("当前进化准入{}任务，匹配窗口待测；暂用最近{}任务的实测吞吐，不作线性倍增。".format(evolution_slots, selected["concurrency"]))
    if not resources["branch_caps_fit_adaptation_limit"]:
        notes.append("CPU评估与GPU微调的分组上限之和超过总准入上限；两分支不能同时满额，当前max公式会偏乐观，需按实际配额重估。")
    result = {"format": "loki_performance_remaining_scenarios_v1", "generated_unix": time.time(),
              "run_dir": str(run), "resources": resources, "progress": progress,
              "gpu_windows": window_rows, "evolution": evolution,
              "evaluation": evaluation, "finetune": finetune, "total": total,
              "notes_zh": notes, "warnings": warnings, "sources": sources}
    if write:
        atomic_json(run / "performance_estimate.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    result = generate_estimate(args.run_dir)
    if result.get("obsolete"):
        print(json.dumps({"output": str(args.run_dir / "performance_estimate.json"),
                          "status": result["status"], "full_batch_eta_enabled": False}, ensure_ascii=False))
        return
    print(json.dumps({"output": str(args.run_dir / "performance_estimate.json"),
                      "evolution_days": result["evolution"]["remaining_days_range"],
                      "evaluation_days": result["evaluation"]["remaining_days_range"],
                      "finetune_days": result["finetune"]["remaining_days_range"],
                      "total_days": result["total"]["remaining_days_range"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Explicit full-budget Loki jobs, deterministic elite selection, and recovery.

Only run-one launches a training process. jobs and collect are orchestration
interfaces for reproduction.pipeline; job manifests contain executable argv.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("LOKI_PYTHON") or sys.executable
TASK_STEPS = {"obstacle": 5000000, "many_obstacle": 5000000,
              "patrol": 5000000, "incline": 5000000, "push_box_incline": 5000000,
              "bump": 15000000, "manipulation_ball": 20000000, "exploration": 20000000}
FINETUNE_TASKS = ["many_obstacle", "bump", "incline", "push_box_incline"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(str(temporary), str(path))


def environment(gpu=1):
    """Portable child environment; gpu=None preserves the allocated CUDA mask.

    Explicit gpu keeps the original controller's single-GPU masking interface.
    New multi-GPU launchers pass None and select logical devices in trainer argv.
    """
    executable = shutil.which(PYTHON) or PYTHON
    prefix = Path(executable).expanduser().resolve().parents[1]
    configured_native = os.environ.get("LOKI_NATIVE_DIR")
    native = Path(configured_native).expanduser().resolve() if configured_native else prefix / "share/loki-native"
    paths = [str(REPO), str(REPO / "metamorph"), str(REPO / "derl")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    result = {"PATH": str(prefix / "bin") + os.pathsep + os.environ.get("PATH", ""),
              "PYTHONPATH": os.pathsep.join(paths), "MUJOCO_PY_FORCE_CPU": "1",
              "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMEXPR_NUM_THREADS": "1", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true",
              "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}
    if gpu is not None:
        result.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        result["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if "CUDA_DEVICE_ORDER" in os.environ:
        result["CUDA_DEVICE_ORDER"] = os.environ["CUDA_DEVICE_ORDER"]
    mujoco = os.environ.get("MUJOCO_PY_MUJOCO_PATH")
    if not mujoco and (configured_native or native.is_dir()):
        mujoco = str(native / "mujoco210")
    libraries = []
    if mujoco:
        result["MUJOCO_PY_MUJOCO_PATH"] = mujoco
        libraries.append(str(Path(mujoco).expanduser() / "bin"))
    if configured_native or native.is_dir():
        libraries.append(str(native / "osmesa/usr/lib/x86_64-linux-gnu"))
    libraries.append(str(prefix / "lib"))
    if os.environ.get("LD_LIBRARY_PATH"):
        libraries.append(os.environ["LD_LIBRARY_PATH"])
    result["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    return result


def budget(steps, multi):
    envs, timesteps = (32, 2560) if multi else (32, 128)
    iters = steps // (envs * timesteps)
    return {"max_state_action_pairs": steps, "ppo_iterations": iters,
            "actual_training_steps": iters * envs * timesteps, "num_envs": envs,
            "timesteps": timesteps, "ppo_epochs": 8 if multi else 4,
            "batch_size": 5120 if multi else 512}


def job(run, ident, stage, output, command, cwd, gpu, steps, multi, **extra):
    return {"id": ident, "stage": stage, "command": list(map(str, command)),
            "cwd": str(cwd), "env": environment(gpu),
            "log": str(run / "logs/downstream" / (ident + ".log")),
            "output_dir": str(output),
            "expected_files": [str(output / "Unimal-v0.pt"), str(output / "Unimal-v0_results.json"),
                               str(output / "training_progress.json")],
            "status_path": str(run / "job_status" / (ident + ".json")),
            "resume_state": str(output / "last_training_state.pt"),
            "budget": budget(steps, multi), **extra}


def make_jobs(args):
    run = Path(args.run_dir).resolve()
    rows = []
    if args.stage == "evolution":
        if not args.vae_dir or not args.cluster_dir:
            raise ValueError("evolution jobs require --vae-dir and --cluster-dir")
        for cluster in range(40):
            output = run / "evolution" / ("cluster_{:02d}".format(cluster))
            command = [PYTHON, "tools/train_loki.py", "--cfg", "configs/ft.yaml",
                       "--vae_path", str(Path(args.vae_dir).resolve()), "--resume-state", "auto",
                       "OUT_DIR", output, "LOKI.TRAIN", "True", "LOKI.NUM_WALKER", "20",
                       "LOKI.NUM_DROP_WALKER", "2", "LOKI.DROP_FREQ", "2", "LOKI.DROP_WARMUP", "2",
                       "LOKI.SAMPLE_SIZE", "128", "LOKI.MUTATE_SAMPLE", "False",
                       "LOKI.NUM_CLUSTERS", "40", "LOKI.CLUSTER_LABEL", cluster,
                       "LOKI.CLUSTER_TAR_DIR", str(Path(args.cluster_dir).resolve()),
                       "LOKI.RESUME_ITER", "-1", "PPO.MAX_STATE_ACTION_PAIRS", "1e8",
                       "LOG_PERIOD", "10", "DEVICE", "cuda:0", "ENV.TYPE", "ft", "RNG_SEED", args.seed]
            rows.append(job(run, "evolution_cluster_{:02d}".format(cluster), "evolution", output,
                            command, REPO / "metamorph", args.gpu, 100000000, True,
                            cluster=cluster, seed=args.seed))
    else:
        selection = json.loads((run / "selection.json").read_text())
        if not selection.get("complete") or len(selection["elites"]) != 100:
            raise ValueError("Complete 40-cluster collection and 100 elites are required")
        if args.stage == "evaluation":
            for task, steps in TASK_STEPS.items():
                for elite in selection["elites"]:
                    for seed in [args.seed + index * 100 for index in range(5)]:
                        ident = "evaluation_{}_{}_seed{}".format(task, elite["id"], seed)
                        output = run / "evaluation" / task / (elite["id"] + "_seed" + str(seed))
                        command = [PYTHON, str(Path(__file__).resolve()), "eval-worker",
                                   "--task", task, "--xml", elite["xml"], "--output-dir", output,
                                   "--seed", seed]
                        rows.append(job(run, ident, "evaluation", output, command, REPO / "derl",
                                        args.gpu, steps, False, task=task, elite_id=elite["id"], seed=seed))
        elif args.stage == "finetune":
            for cluster in selection["top_clusters"][:10]:
                source = run / "evolution" / ("cluster_{:02d}".format(cluster))
                walkers = run / "selected_clusters" / ("cluster_{:02d}".format(cluster))
                for task in FINETUNE_TASKS:
                    output = run / "finetune" / task / ("cluster_{:02d}".format(cluster))
                    cfg_file = "configs/obstacle.yaml" if task == "many_obstacle" else "configs/{}.yaml".format(task)
                    command = [PYTHON, "tools/train_ppo.py", "--cfg", cfg_file,
                               "--resume-state", "auto", "LOKI.FINETUNE", "True", "OUT_DIR", output,
                               "ENV.WALKER_DIR", walkers, "PPO.CHECKPOINT_PATH", source / "Unimal-v0.pt",
                               "MODEL.FINETUNE.FULL_MODEL", "True", "ENV_TYPE", task,
                               "PPO.MAX_STATE_ACTION_PAIRS", "1e8", "DEVICE", "cuda:0",
                               "RNG_SEED", args.seed]
                    if task == "many_obstacle":
                        command += ["OBJECT.NUM_OBSTACLES", "150"]
                    rows.append(job(run, "finetune_{}_cluster_{:02d}".format(task, cluster), "finetune",
                                    output, command, REPO / "metamorph", args.gpu, 100000000,
                                    True, task=task, cluster=cluster, seed=args.seed))
    result = {"schema": "loki_downstream_jobs_v1", "run_dir": str(run), "stage": args.stage,
              "evolution_seed": args.seed, "jobs": rows}
    if args.output:
        atomic_json(args.output, result)
        print(json.dumps({"output": str(Path(args.output).resolve()), "jobs": len(rows), "stage": args.stage}))
    else:
        print(json.dumps(result, indent=2))
    return result


def mean(values):
    values = [float(value) for value in values if math.isfinite(float(value))]
    return sum(values) / len(values) if values else None


def collect(args):
    run = Path(args.run_dir).resolve()
    clusters = []
    for cluster in range(40):
        output = run / "evolution" / ("cluster_{:02d}".format(cluster))
        result_path = output / "Unimal-v0_results.json"
        progress_path = output / "training_progress.json"
        if not result_path.is_file() or not progress_path.is_file():
            continue
        progress = json.loads(progress_path.read_text())
        if progress["completed_training_steps"] < budget(100000000, True)["actual_training_steps"]:
            continue
        result = json.loads(result_path.read_text())
        pool = Path(progress["pool_root"]) if progress.get("pool_root") else output
        pool_iter = str(progress["iteration"])
        agents = []
        for key, value in result.items():
            if key == "__env__" or not key.isdigit():
                continue
            score = mean(value.get("reward", {}).get("reward", [])[-100:])
            if score is not None:
                agents.append({"id": "cluster{:02d}_agent{:02d}".format(cluster, int(key)),
                               "cluster": cluster, "walker": key, "training_reward": score,
                               "source_xml": str(pool / "xml_step" / pool_iter / (key + ".xml")),
                               "source_pkl": str(pool / "unimal_pkl_recons_sample" / pool_iter / (key + ".pkl"))})
        agents.sort(key=lambda item: (-item["training_reward"], item["id"]))
        score = mean(result["__env__"]["reward"].get("reward", [])[-100:])
        if len(agents) < 3 or score is None:
            raise ValueError("Insufficient final-pool reward observations for cluster {}".format(cluster))
        clusters.append({"cluster": cluster, "training_reward": score, "agents": agents,
                         "pool_root": str(pool), "pool_iteration": pool_iter})
    clusters.sort(key=lambda item: (-item["training_reward"], item["cluster"]))
    complete = len(clusters) == 40
    if not complete and not args.allow_partial:
        raise ValueError("Only {}/40 clusters have completed".format(len(clusters)))
    selected = []
    if complete:
        selected = [agent for cluster in clusters for agent in cluster["agents"][:2]]
        thirds = sorted([cluster["agents"][2] for cluster in clusters],
                        key=lambda item: (-item["training_reward"], item["id"]))[:20]
        selected += thirds
        for agent in selected:
            for key, extension in [("xml", ".xml"), ("pkl", ".pkl")]:
                target = run / "elites" / key / (agent["id"] + extension)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(agent["source_" + key], str(target))
                agent[key] = str(target)
        for cluster in clusters[:10]:
            destination = run / "selected_clusters" / ("cluster_{:02d}".format(cluster["cluster"]))
            for walker in range(20):
                for source_dir, target_dir, extension in [
                    ("xml_step", "xml", ".xml"),
                    ("unimal_pkl_recons_sample", "unimal_pkl_recons_sample/0", ".pkl")]:
                    source = Path(cluster["pool_root"]) / source_dir / cluster["pool_iteration"] / (str(walker) + extension)
                    target = destination / target_dir / (str(walker) + extension)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(source), str(target))
                    if target_dir == "xml":
                        initial_xml = destination / "xml_step/0" / (str(walker) + extension)
                        initial_xml.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(source), str(initial_xml))
                    else:
                        original_metadata = destination / "unimal_init" / (str(walker) + extension)
                        original_metadata.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(source), str(original_metadata))
    selection = {"complete": complete, "clusters_completed": len(clusters),
                 "selection_rule": "Mean final-pool training reward over last 100 recorded values; two elites per cluster, plus best third elite from twenty clusters; deterministic id tie-break.",
                 "top_clusters": [item["cluster"] for item in clusters[:10]],
                 "clusters": clusters, "elites": selected, "updated_unix": time.time()}
    atomic_json(run / "selection.json", selection)
    print(json.dumps({"complete": complete, "clusters_completed": len(clusters), "elites": len(selected)}))
    return selection


def run_one(args):
    document = json.loads(Path(args.jobs).read_text())
    item = next(row for row in document["jobs"] if row["id"] == args.job_id)
    output = Path(item["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    log = Path(item["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    state = {"id": item["id"], "stage": item["stage"], "status": "running",
             "started_unix": time.time(), "command": item["command"], "log": str(log)}
    atomic_json(item["status_path"], state)
    env = dict(os.environ)
    env.update(item["env"])
    with log.open("a", buffering=1) as handle:
        process = subprocess.Popen(item["command"], cwd=item["cwd"], env=env,
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        state["pid"] = process.pid
        atomic_json(item["status_path"], state)
        def stop(signum, _frame):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        code = process.wait()
    missing = [path for path in item["expected_files"] if not Path(path).is_file()]
    progress_file = output / "training_progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.is_file() else {}
    finished = progress.get("completed_training_steps", 0) >= item["budget"]["actual_training_steps"]
    success = code == 0 and not missing and finished
    state.update(status="complete" if success else "failed", exit_code=code,
                 finished_unix=time.time(), missing_outputs=missing, progress=progress)
    atomic_json(item["status_path"], state)
    print(json.dumps(state))
    return 0 if success else (code if code > 0 else 1)


def eval_worker(args):
    # Resolve the original DERL namespace before repository-level tools/.
    sys.path[:0] = [str(REPO / "derl"), str(REPO / "derl/tools"), str(REPO)]
    import numpy as np
    import torch
    import yaml
    from derl.config import cfg
    from derl.algos.ppo.ppo import PPO
    from derl.utils import sample as sample_utils
    from reproduction import training_state
    config = yaml.safe_load((REPO / "derl/configs/eval" / (args.task + ".yml")).read_text())
    # Correct the upstream quoted-key typo without altering task settings.
    if 'OBS_TYPES"' in config.get("ENV", {}):
        config["ENV"]["OBS_TYPES"] = config["ENV"].pop('OBS_TYPES"')
    cfg.merge_from_other_cfg(type(cfg)(config))
    cfg.OUT_DIR = str(Path(args.output_dir).resolve())
    cfg.ENV_TYPE = args.task
    cfg.RNG_SEED = args.seed
    cfg.PPO.MAX_STATE_ACTION_PAIRS = TASK_STEPS[args.task]
    cfg.PPO.MAX_ITERS = int(cfg.PPO.MAX_STATE_ACTION_PAIRS) // cfg.PPO.TIMESTEPS // cfg.PPO.NUM_ENVS
    cfg.USE_GPU = False
    output = Path(cfg.OUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(cfg.dump())
    sample_utils.set_seed(args.seed, use_strong_seeding=False)
    torch.set_num_threads(1)
    trainer = PPO(xml_file=str(Path(args.xml).resolve()))
    trainer._reproduction_checkpoint_enabled = True
    state = training_state.load_requested("auto", cfg, "evaluation")
    training_state.restore(trainer, state)
    trainer.train()
    trainer.save_model(str(output / "Unimal-v0.pt"))
    trainer.save_rewards(str(output / "Unimal-v0_results.json"))
    metadata = {key: float(np.mean(value[-100:])) for key, value in trainer.mean_ep_rews.items() if value}
    metadata.update(seed=args.seed, task=args.task, xml=str(Path(args.xml).resolve()))
    atomic_json(output / "metadata.json", metadata)
    trainer.envs.close()
    return 0


def summarize(args):
    import numpy as np
    run = Path(args.run_dir).resolve()
    protocol_path = run / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    expected_seeds = protocol.get("evaluation", {}).get("seeds", [3429 + index * 100 for index in range(5)])
    if len(expected_seeds) != 5 or len(set(expected_seeds)) != 5:
        raise ValueError("Evaluation aggregation requires five distinct expected seeds")
    result = {"schema": "loki_downstream_summary_v1", "updated_unix": time.time(),
              "run_dir": str(run), "evolution": [], "evaluation": [], "finetune": [],
              "stage_counts": {}, "task_metrics": [], "selection_path": str(run / "selection.json")}
    result["evaluation_aggregation_rules"] = {
        "expected_seeds": expected_seeds,
        "per_seed_summary": "Arithmetic mean of the final 100 recorded PPOTrainer.mean_ep_rews values; fewer only when the original history is shorter. These are recorded rollout-level summaries, not raw episode returns.",
        "metric": "__reward__push for manipulation_ball; reward for every other evaluation task.",
        "primary_all5_seed_mean": "Wait for complete full-budget results for all five expected seeds, then average their untruncated per-seed summaries. Rank agents by this primary score.",
        "legacy_per_seed_summary": "Apply Python int() truncation toward zero to each per-seed summary, matching derl/tools/evo_single_proc.py:ppo_train metadata serialization.",
        "legacy_best3_seed_mean": "After all five expected seeds complete, average the highest three integer-truncated seed summaries, matching select_top_k_agent_env(num_seeds=3).",
        "primary_top10_mean": "Mean of the ten highest primary all-five-seed agent scores, available only when at least ten agents have all five expected seeds complete.",
        "legacy_top10_mean": "Separately rank fully completed agents by legacy_best3_seed_mean and average the ten highest scores; equivalent to averaging their 30 selected legacy seed summaries. Require at least ten fully completed agents.",
        "partial": "List agents missing any expected complete seed separately; expose completed-seed and in-progress observations only with explicit partial labels. Exclude them from both primary and legacy rankings.",
        "upstream_source": "derl/tools/evo_single_proc.py:ppo_train and select_top_k_agent_env; no training or reward history is modified."
    }
    patterns = {"evolution": "evolution/cluster_*", "evaluation": "evaluation/*/*_seed*",
                "finetune": "finetune/*/cluster_*"}
    for stage, pattern in patterns.items():
        for output in sorted(run.glob(pattern)):
            if not output.is_dir():
                continue
            progress_path = output / "training_progress.json"
            progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
            source = output / "Unimal-v0_results.json"
            raw = json.loads(source.read_text()) if source.is_file() else {}
            task = output.parent.name if stage != "evolution" else None
            maximum = TASK_STEPS[task] if stage == "evaluation" else 100000000
            completed = progress.get("completed_training_steps", 0)
            complete = completed >= budget(maximum, stage != "evaluation")["actual_training_steps"] and bool(raw)
            row = {"status": "complete" if complete else "running", "output_dir": str(output),
                   "completed_training_steps": completed, "source": str(source if raw else progress_path),
                   "checkpoint_path": str(output / "last_training_state.pt")}
            if stage == "evolution":
                row["cluster"] = int(output.name.split("_")[-1])
            else:
                row["task"] = task
                if stage == "finetune":
                    row["cluster"] = int(output.name.split("_")[-1])
                else:
                    row["elite_id"], seed = output.name.rsplit("_seed", 1)
                    row["seed"] = int(seed)
            if stage == "evaluation":
                reward_key = "__reward__push" if task == "manipulation_ball" else "reward"
                curve = raw.get("rewards", {}).get(reward_key, [])
            else:
                curve = raw.get("__env__", {}).get("reward", {}).get("reward", [])
            curve = [float(value) for value in curve if math.isfinite(float(value))]
            if not curve and not (stage == "evaluation" and task == "manipulation_ball"):
                curve = progress.get("reward_curve", [])
            row["reward_curve"] = curve
            if complete:
                row["mean_reward"] = mean(curve[-100:])
                if stage == "evaluation" and curve:
                    row["legacy_integer_reward"] = int(np.mean(curve[-100:]))
            elif curve:
                row["partial_reward"] = mean(curve[-100:])
            result[stage].append(row)
        result["stage_counts"][stage] = {"planned": {"evolution": 40, "evaluation": 4000, "finetune": 40}[stage],
                                          "started": len(result[stage]),
                                          "complete": sum(row["status"] == "complete" for row in result[stage])}
    for task in TASK_STEPS:
        grouped = {}
        for row in result["evaluation"]:
            if row["task"] == task and row["seed"] in expected_seeds:
                grouped.setdefault(row["elite_id"], {})[row["seed"]] = row
        agents, partial_agents = [], []
        for elite_id, seed_rows in sorted(grouped.items()):
            completed = {seed: row["mean_reward"] for seed, row in seed_rows.items()
                         if row["status"] == "complete" and row.get("mean_reward") is not None}
            seed_values = [{"seed": seed, "mean_reward": completed[seed],
                            "legacy_integer_reward": seed_rows[seed]["legacy_integer_reward"]}
                           for seed in expected_seeds if seed in completed]
            if len(completed) < 5:
                partial_agents.append({
                    "elite_id": elite_id, "completed_seed_count": len(completed),
                    "completed_seeds": [seed for seed in expected_seeds if seed in completed],
                    "missing_complete_seeds": [seed for seed in expected_seeds if seed not in completed],
                    "partial_completed_seed_mean": mean(list(completed.values())),
                    "completed_seed_observations": seed_values,
                    "in_progress_seed_observations": [
                        {"seed": seed, "partial_reward": row.get("partial_reward"),
                         "completed_training_steps": row["completed_training_steps"]}
                        for seed, row in sorted(seed_rows.items()) if seed not in completed]})
                continue
            legacy_best = sorted(seed_values, key=lambda item: (-item["legacy_integer_reward"], item["seed"]))[:3]
            primary = mean(list(completed.values()))
            agents.append({
                "elite_id": elite_id, "completed_seed_count": 5, "mean_reward": primary,
                "all5_seed_mean": primary, "seed_observations": seed_values,
                "legacy_all5_seed_mean": mean([item["legacy_integer_reward"] for item in seed_values]),
                "legacy_best3_seed_mean": mean([item["legacy_integer_reward"] for item in legacy_best]),
                "legacy_best3_seeds": [item["seed"] for item in legacy_best]})
        agents.sort(key=lambda item: (-item["mean_reward"], item["elite_id"]))
        legacy_agents = sorted(agents, key=lambda item: (-item["legacy_best3_seed_mean"], item["elite_id"]))
        task_row = {"task": task, "reward_metric": "__reward__push" if task == "manipulation_ball" else "reward",
                    "expected_seeds": expected_seeds, "agents_with_all_five_seeds": len(agents),
                    "agents": agents, "partial_agents": partial_agents,
                    "legacy_agents": [{"elite_id": item["elite_id"],
                                       "legacy_best3_seed_mean": item["legacy_best3_seed_mean"]}
                                      for item in legacy_agents]}
        if len(agents) >= 10:
            task_row["top10_mean_reward"] = mean([item["mean_reward"] for item in agents[:10]])
            task_row["top10_agent_ids"] = [item["elite_id"] for item in agents[:10]]
            task_row["legacy_top10_mean"] = mean([item["legacy_best3_seed_mean"] for item in legacy_agents[:10]])
            task_row["legacy_top10_agent_ids"] = [item["elite_id"] for item in legacy_agents[:10]]
        result["task_metrics"].append(task_row)
    atomic_json(run / "downstream_summary.json", result)
    print(json.dumps({"summary": str(run / "downstream_summary.json"), "stage_counts": result["stage_counts"]}))
    return 0


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="operation", required=True)
    plans = subs.add_parser("jobs")
    plans.add_argument("--stage", choices=["evolution", "evaluation", "finetune"], required=True)
    plans.add_argument("--run-dir", required=True)
    plans.add_argument("--vae-dir")
    plans.add_argument("--cluster-dir")
    plans.add_argument("--seed", type=int, default=3429)
    plans.add_argument("--gpu", type=int, default=1)
    plans.add_argument("--output")
    worker = subs.add_parser("run-one")
    worker.add_argument("--jobs", required=True)
    worker.add_argument("--job-id", required=True)
    gather = subs.add_parser("collect")
    gather.add_argument("--run-dir", required=True)
    gather.add_argument("--allow-partial", action="store_true")
    evaluation = subs.add_parser("eval-worker")
    evaluation.add_argument("--task", choices=list(TASK_STEPS), required=True)
    evaluation.add_argument("--xml", required=True)
    evaluation.add_argument("--output-dir", required=True)
    evaluation.add_argument("--seed", type=int, required=True)
    summary = subs.add_parser("summarize")
    summary.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    if args.operation == "jobs":
        make_jobs(args)
        return 0
    if args.operation == "collect":
        collect(args)
        return 0
    if args.operation == "run-one":
        return run_one(args)
    if args.operation == "summarize":
        return summarize(args)
    return eval_worker(args)


if __name__ == "__main__":
    sys.exit(main())

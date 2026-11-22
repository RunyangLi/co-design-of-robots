"""CPU-only full-shape DERL PPO throughput pilot, isolated from formal results."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import threading

from reproduction.downstream import PYTHON, REPO, TASK_STEPS, environment, budget, atomic_json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def affinity_list(value):
    result = set()
    for part in value.split(','):
        ends = part.split('-')
        if len(ends) == 1:
            result.add(int(ends[0]))
        elif len(ends) == 2:
            result.update(range(int(ends[0]), int(ends[1]) + 1))
        else:
            raise ValueError('Invalid CPU affinity list')
    return result


class ResourceMonitor:
    """Read /proc for pilot descendants; never inspect other workload state."""
    def __init__(self):
        self.lock = threading.Lock()
        self.processes = {}
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.run, daemon=True)

    def add(self, process):
        with self.lock:
            self.processes[process.pid] = process

    def remove(self, process):
        with self.lock:
            self.processes.pop(process.pid, None)

    def run(self):
        page = os.sysconf('SC_PAGE_SIZE')
        while not self.stop_event.is_set():
            with self.lock:
                parents = list(self.processes)
            seen, rss = set(), 0
            queue = [(pid, os.getpid()) for pid in parents]
            while queue:
                pid, parent = queue.pop()
                if pid in seen:
                    continue
                try:
                    fields = Path('/proc/{}/stat'.format(pid)).read_text().rsplit(')', 1)[1].split()
                    if int(fields[1]) != parent:
                        continue
                    seen.add(pid)
                    rss += max(0, int(fields[21])) * page
                    children = Path('/proc/{}/task/{}/children'.format(pid, pid)).read_text().split()
                    queue.extend((int(child), pid) for child in children)
                except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
                    continue
            self.samples.append({'unix': time.time(), 'active_case_processes': len(parents),
                                 'descendant_processes': len(seen), 'summed_rss_bytes': rss})
            self.stop_event.wait(.5)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=3)


def prepare_shapes(run, output):
    from lxml import etree
    source = output / "inputs"
    source.mkdir(parents=True, exist_ok=True)
    result = []
    for name, cluster in [("medium_pool1", 1), ("long_pool0", 0)]:
        base = run / "evolution" / ("cluster_{:02d}".format(cluster))
        for attempt in range(3):
            progress = json.loads((base / "training_progress.json").read_text())
            original = Path(progress["pool_root"]) / "xml_step" / str(progress["iteration"]) / "0.xml"
            try:
                data = original.read_bytes()
                break
            except FileNotFoundError:
                if attempt == 2:
                    raise
        target = source / (name + ".xml")
        target.write_bytes(data)
        root = etree.fromstring(data)
        result.append({"name": name, "path": str(target), "source": str(original),
                       "source_kind": "current_completed_checkpoint_pool", "sha256": digest(data),
                       "limbs": len([node for node in root.iter("body") if node.get("name", "").startswith("limb/")])})
    diagnostics = json.loads((run / "clustering/diagnostics.json").read_text())
    cluster, example = min(((int(cluster), examples[0])
                            for cluster, examples in diagnostics["nearest_center_examples"].items()),
                           key=lambda pair: (pair[1]["sequence_length"], pair[0]))
    archive = run / "clustering/cluster_tars" / ("latent_cluster40_{}.tar".format(cluster))
    key = example["sample_key"]
    with tarfile.open(str(archive), "r") as tar:
        member = next(item for item in tar.getmembers()
                      if Path(item.name).name == key + ".xml")
        data = tar.extractfile(member).read()
    target = source / "short_centroid_representative.xml"
    target.write_bytes(data)
    root = etree.fromstring(data)
    result.insert(0, {"name": "short_centroid_representative", "path": str(target),
                      "source": str(archive) + "::" + member.name,
                      "source_kind": "nearest_original_cluster_center", "cluster": cluster,
                      "sample_key": key, "distance_to_center": example["distance_to_assigned_original_center"],
                      "sha256": digest(data),
                      "limbs": len([node for node in root.iter("body") if node.get("name", "").startswith("limb/")])})
    atomic_json(output / "shape_inputs.json", result)
    return result


def worker(args):
    # Keep the original DERL module namespace and original full-task LR horizon.
    sys.path[:0] = [str(REPO / "derl"), str(REPO / "derl/tools"), str(REPO)]
    import numpy as np
    import resource
    import torch
    import yaml
    from derl.config import cfg
    from derl.algos.ppo.ppo import PPO
    from derl.utils import sample as sampling
    config = yaml.safe_load((REPO / "derl/configs/eval" / (args.task + ".yml")).read_text())
    if 'OBS_TYPES"' in config.get("ENV", {}):
        config["ENV"]["OBS_TYPES"] = config["ENV"].pop('OBS_TYPES"')
    cfg.merge_from_other_cfg(type(cfg)(config))
    cfg.OUT_DIR = str(Path(args.output_dir).resolve())
    cfg.ENV_TYPE = args.task
    cfg.USE_GPU = False
    cfg.RNG_SEED = 3429
    cfg.PPO.MAX_STATE_ACTION_PAIRS = TASK_STEPS[args.task]
    cfg.PPO.MAX_ITERS = int(cfg.PPO.MAX_STATE_ACTION_PAIRS) // cfg.PPO.NUM_ENVS // cfg.PPO.TIMESTEPS
    assert (cfg.PPO.NUM_ENVS, cfg.PPO.TIMESTEPS, cfg.PPO.EPOCHS, cfg.PPO.BATCH_SIZE) == (32, 128, 4, 512)
    torch.set_num_threads(1)
    sampling.set_seed(3429, use_strong_seeding=False)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(cfg.dump())
    start = time.perf_counter()
    trainer = PPO(xml_file=str(Path(args.xml).resolve()))
    trainer._reproduction_checkpoint_enabled = True
    initialized = time.perf_counter()
    updates = []
    original = trainer.train_on_batch
    last = [initialized]
    class PilotComplete(Exception):
        pass
    def measured_update():
        before = time.perf_counter()
        original()
        after = time.perf_counter()
        updates.append({"index": len(updates), "rollout_and_bookkeeping_seconds": before - last[0],
                        "ppo_update_seconds": after - before, "total_seconds": after - last[0]})
        last[0] = after
        if len(updates) >= args.updates:
            raise PilotComplete()
    trainer.train_on_batch = measured_update
    try:
        trainer.train()
    except PilotComplete:
        pass
    end = time.perf_counter()
    trainer.envs.close()
    assert len(updates) == args.updates
    steady = updates[2:] if len(updates) >= 8 else updates[1:]
    steps_per_update = cfg.PPO.NUM_ENVS * cfg.PPO.TIMESTEPS
    result = {"format": "loki_derl_cpu_throughput_pilot_v1", "formal_result": False,
              "task": args.task, "shape": args.shape_name, "xml": str(Path(args.xml).resolve()),
              "xml_sha256": digest(Path(args.xml).read_bytes()), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "parallel_pilot_jobs": args.parallel, "torch_threads": torch.get_num_threads(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "nice": os.getpriority(os.PRIO_PROCESS, 0),
              "num_envs": cfg.PPO.NUM_ENVS, "envs_in_series": cfg.VECENV.IN_SERIES,
              "rollout_steps": cfg.PPO.TIMESTEPS, "ppo_epochs": cfg.PPO.EPOCHS,
              "ppo_batch_size": cfg.PPO.BATCH_SIZE, "parameter_dtype": str(next(trainer.actor_critic.parameters()).dtype),
              "formal_task_step_cap_unchanged": TASK_STEPS[args.task],
              "formal_lr_horizon_iterations_unchanged": cfg.PPO.MAX_ITERS,
              "actual_pilot_updates": len(updates), "actual_pilot_training_steps": len(updates) * steps_per_update,
              "initialization_seconds": initialized - start, "training_seconds": end - initialized,
              "initialization_plus_training_seconds": end - start,
              "training_steps_per_second": len(updates) * steps_per_update / (end - initialized),
              "steady_steps_per_second": len(steady) * steps_per_update / sum(item["total_seconds"] for item in steady),
              "steady_update_indices": [item["index"] for item in steady], "updates": updates,
              "cpu_seconds_self_plus_reaped_workers": sum(getattr(resource.getrusage(which), field)
                   for which in [resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN] for field in ["ru_utime", "ru_stime"]),
              "finished_unix": time.time()}
    atomic_json(output / "result.json", result)
    print(json.dumps({key: result[key] for key in ["task", "shape", "initialization_seconds", "training_seconds", "steady_steps_per_second"]}), flush=True)


def aggregate(output, shapes, parallel):
    results = [json.loads(path.read_text()) for path in output.glob("cases/*/result.json")]
    summaries = []
    for task in TASK_STEPS:
        group = [row for row in results if row["task"] == task]
        if not group:
            continue
        rates = [row["steady_steps_per_second"] for row in group]
        init = [row["initialization_seconds"] for row in group]
        steps = budget(TASK_STEPS[task], False)["actual_training_steps"]
        summaries.append({"task": task, "shapes_measured": len(group),
                          "steady_steps_per_second_min": min(rates), "steady_steps_per_second_max": max(rates),
                          "initialization_seconds_min": min(init), "initialization_seconds_max": max(init),
                          "actual_steps_per_formal_job": steps, "formal_jobs": 500,
                          "estimated_cpu_job_hours_min": (steps / max(rates) + min(init)) * 500 / 3600,
                          "estimated_cpu_job_hours_max": (steps / min(rates) + max(init)) * 500 / 3600})
    summary = {"format": "loki_downstream_cpu_budget_pilot_summary_v1", "formal_results": False,
               "parallel_pilot_jobs": parallel, "planned_cases": len(TASK_STEPS) * len(shapes),
               "completed_cases": len(results), "complete": len(results) == len(TASK_STEPS) * len(shapes),
               "morphologies": shapes, "tasks": summaries,
               "estimated_total_cpu_job_hours_min": sum(row["estimated_cpu_job_hours_min"] for row in summaries),
               "estimated_total_cpu_job_hours_max": sum(row["estimated_cpu_job_hours_max"] for row in summaries),
               "unit_definition": "Sum of full CPU-policy job wall-hours; each job includes the original 32 environments and subprocess workers. This is not CPU-core-hours.",
               "extrapolation_limits": "Only 8 early PPO updates on three actual morphologies, one seed; exclude first two updates for steady throughput. Full-task LR horizon, 32env x128 rollout,4epochs,batch512,FP32 unchanged. Later learned locomotion/reset rates and higher production concurrency can change throughput. Not a measured full-task completion ETA.",
               "updated_unix": time.time()}
    atomic_json(output / "summary.json", summary)
    return summary


def orchestrate(args):
    run = Path(args.run_dir).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else run / "performance/20261114/cpu_stage_budget"
    output.mkdir(parents=True, exist_ok=True)
    inputs = output / "shape_inputs.json"
    if inputs.is_file():
        shapes = json.loads(inputs.read_text())
    elif args.inputs_manifest:
        shapes = json.loads(Path(args.inputs_manifest).read_text())
        for shape in shapes:
            data = Path(shape['path']).read_bytes()
            if digest(data) != shape['sha256']:
                raise ValueError('Pinned morphology SHA256 differs: ' + shape['name'])
            shape['copied_from_pilot_input'] = shape['path']
            target = output / 'inputs' / (shape['name'] + '.xml')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            shape['path'] = str(target)
        atomic_json(inputs, shapes)
    else:
        shapes = prepare_shapes(run, output)
    for shape in shapes:
        if digest(Path(shape['path']).read_bytes()) != shape['sha256']:
            raise ValueError('Pinned morphology changed: ' + shape['name'])
    jobs = [(task, shape) for task in TASK_STEPS for shape in shapes]
    settings = {'parallel': args.parallel, 'updates': args.updates,
                'cpu_affinity': sorted(os.sched_getaffinity(0)),
                'nice': os.getpriority(os.PRIO_PROCESS, 0), 'cases': len(jobs),
                'actual_steps_per_case': args.updates * 32 * 128,
                'formal_results': False, 'cuda_visible_devices': '',
                'inputs_manifest': str(inputs), 'prepared_unix': time.time()}
    atomic_json(output / 'pilot_plan.json', settings)
    if args.prepare_only:
        print(json.dumps(dict(settings, status='prepared_not_started', output_dir=str(output))))
        return
    env = dict(os.environ)
    env.update(environment())
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(map(str, [REPO, REPO / "derl", REPO / "metamorph"]))
    monitor = ResourceMonitor()
    def launch(item):
        task, shape = item
        case = output / "cases" / (task + "__" + shape["name"])
        case.mkdir(parents=True, exist_ok=True)
        if (case / "result.json").is_file():
            return json.loads((case / "result.json").read_text())
        command = [PYTHON, "-m", "reproduction.stage_budget_benchmark", "--worker", "--task", task,
                   "--xml", shape["path"], "--shape-name", shape["name"],
                   "--output-dir", str(case), "--updates", str(args.updates), "--parallel", str(args.parallel)]
        if args.cpu_affinity:
            command += ['--cpu-affinity', args.cpu_affinity]
        if args.nice is not None:
            command += ['--nice', str(args.nice)]
        with (case / "worker.log").open("a") as handle:
            process = subprocess.Popen(command, cwd=str(REPO / "derl"), env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            monitor.add(process)
            try:
                code = process.wait()
            finally:
                monitor.remove(process)
        if code:
            raise RuntimeError("CPU pilot failed: {} (see worker.log)".format(case))
        return json.loads((case / "result.json").read_text())
    start = time.time()
    monitor.start()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(launch, item) for item in jobs]
        for future in as_completed(futures):
            value = future.result()
            summary = aggregate(output, shapes, args.parallel)
            print(json.dumps({"task": value["task"], "shape": value["shape"],
                              "steady_steps_per_second": value["steady_steps_per_second"],
                              "completed": summary["completed_cases"], "planned": len(jobs),
                              "wall_seconds": time.time() - start}), flush=True)
    monitor.close()
    wall = time.time() - start
    rows = [json.loads(path.read_text()) for path in output.glob('cases/*/result.json')]
    steps = sum(row['actual_pilot_training_steps'] for row in rows)
    cpu = sum(row['cpu_seconds_self_plus_reaped_workers'] for row in rows)
    resource_summary = {'orchestrator_wall_seconds': wall, 'actual_total_pilot_steps': steps,
                        'aggregate_steps_per_second': steps / wall,
                        'cpu_seconds_self_plus_reaped_workers': cpu, 'average_cpu_cores': cpu / wall,
                        'peak_summed_rss_bytes': max((row['summed_rss_bytes'] for row in monitor.samples), default=0),
                        'peak_descendant_processes': max((row['descendant_processes'] for row in monitor.samples), default=0),
                        'mean_observed_active_cases': sum(row['active_case_processes'] for row in monitor.samples) / max(1, len(monitor.samples)),
                        'rss_definition': 'Sum of pilot process RSS; shared and copy-on-write pages can be counted more than once. Not physical PSS.',
                        'cpu_affinity': settings['cpu_affinity'], 'nice': settings['nice']}
    atomic_json(output / 'resource_samples.json', monitor.samples)
    atomic_json(output / 'pool_throughput.json', resource_summary)
    summary = aggregate(output, shapes, args.parallel)
    summary['pool_throughput'] = resource_summary
    atomic_json(output / 'summary.json', summary)
    print(json.dumps({"summary": str(output / "summary.json"), **resource_summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument('--cpu-affinity')
    parser.add_argument('--nice', type=int)
    parser.add_argument('--inputs-manifest')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--task", choices=list(TASK_STEPS))
    parser.add_argument("--xml")
    parser.add_argument("--shape-name")
    args = parser.parse_args()
    if args.updates < 2 or not 1 <= args.parallel <= 16:
        parser.error("Use at least two updates and one through sixteen CPU pilot jobs")
    if args.cpu_affinity:
        requested = affinity_list(args.cpu_affinity)
        if not requested or not requested <= os.sched_getaffinity(0):
            parser.error('Requested CPU affinity is unavailable')
        os.sched_setaffinity(0, requested)
    if args.nice is not None:
        if args.nice < 5:
            parser.error('CPU pilot nice must be at least 5 when explicitly set')
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < args.nice:
            os.nice(args.nice - current)
    if args.worker:
        return worker(args)
    if not args.run_dir:
        parser.error("--run-dir is required for the CPU pilot controller")
    return orchestrate(args)


if __name__ == "__main__":
    main()

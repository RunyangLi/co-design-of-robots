"""Run independent full-budget Loki clusters on allocated logical CUDA devices.

This module imports only the Python standard library and the lightweight
downstream environment helper. --help/--dry-run never import Torch or MuJoCo,
query GPUs, create directories, or launch trainers. GPUs must already have been
allocated (for example by Slurm); CUDA_VISIBLE_DEVICES is preserved verbatim.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

from reproduction.downstream import PYTHON, REPO, budget, environment


SCHEMA = "loki_parallel_rl_v1"
HISTORICAL = (REPO / "reproduction/runs/epoch191_20261113").resolve()
STEPS = budget(100000000, True)


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(str(temporary), str(path))


def below(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def managed_path(root, path):
    """Reject symlinks below a managed root before reading/writing run files."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise ValueError("Run path is outside its managed root: {}".format(path))
    current = root
    for part in parts:
        if part in (".", ".."):
            raise ValueError("Invalid run path: {}".format(path))
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlinks are not allowed in managed run paths: {}".format(current))
    if not below(path.resolve(), root.resolve()) or below(path.resolve(), HISTORICAL):
        raise ValueError("Resolved run path is outside the new managed run: {}".format(path))
    return path


def integers(values, label, upper, ranges=False):
    result = []
    for text in values:
        for part in text.split(","):
            if ranges and "-" in part:
                ends = part.split("-")
                if len(ends) != 2 or not all(end.isdecimal() for end in ends):
                    raise ValueError("Invalid {} range: {}".format(label, part))
                first, last = map(int, ends)
                if first > last or last > upper:
                    raise ValueError("Invalid {} range: {}".format(label, part))
                selected = range(first, last + 1)
            else:
                if not part.isdecimal():
                    raise ValueError("{} must contain nonnegative integers".format(label))
                selected = [int(part)]
            for value in selected:
                if value > upper:
                    raise ValueError("{} value must be in 0..{}".format(label, upper))
                if value in result:
                    raise ValueError("Duplicate {} value: {}".format(label, value))
                result.append(value)
    return result


def command_for(job, logical_gpu, config):
    device = "cuda:{}".format(logical_gpu)
    return [PYTHON, "tools/train_loki.py", "--cfg", "configs/ft.yaml",
            "--vae_path", config["vae_path"], "--device", device,
            "--resume-state", "auto" if config["resume_state"] == "auto" else "",
            "OUT_DIR", job["output_dir"],
            "LOKI.TRAIN", "True", "LOKI.NUM_WALKER", "20", "LOKI.NUM_DROP_WALKER", "2",
            "LOKI.DROP_FREQ", "2", "LOKI.DROP_WARMUP", "2", "LOKI.SAMPLE_SIZE", "128",
            "LOKI.MUTATE_SAMPLE", "False", "LOKI.NUM_CLUSTERS", "40",
            "LOKI.CLUSTER_LABEL", str(job["cluster"]),
            "LOKI.CLUSTER_TAR_DIR", config["cluster_tar_dir"],
            "LOKI.RESUME_ITER", "-1", "PPO.MAX_STATE_ACTION_PAIRS", "1e8",
            "PPO.NUM_ENVS", "32", "PPO.TIMESTEPS", "2560", "PPO.EPOCHS", "8",
            "PPO.BATCH_SIZE", "5120", "LOG_PERIOD", "10", "DEVICE", device,
            "ENV.TYPE", "ft", "RNG_SEED", str(job["seed"])]


def make_plan(args):
    clusters = integers(args.clusters, "clusters", 39, ranges=True)
    seeds = integers(args.seeds, "seeds", 4294967295)
    if args.num_gpus < 1 or args.per_gpu < 1:
        raise ValueError("--num-gpus and --per-gpu must be positive")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        visible = [item.strip() for item in mask.split(",") if item.strip()]
        if not visible or mask.strip() in ("-1", "NoDevFiles"):
            raise ValueError("CUDA_VISIBLE_DEVICES exposes no GPUs; allocate GPUs before launching")
        if args.num_gpus > len(visible):
            raise ValueError("--num-gpus exceeds the {} entries in CUDA_VISIBLE_DEVICES".format(len(visible)))
    root = Path(args.output_root).expanduser().resolve()
    if below(root, HISTORICAL) or root == REPO or below(REPO, root):
        raise ValueError("Choose a new output root outside the historical epoch191 run and repository ancestors")
    config = {"cluster_tar_dir": str(Path(args.cluster_tar_dir).expanduser().resolve()),
              "vae_path": str(Path(args.vae_path).expanduser().resolve()),
              "clusters": clusters, "seeds": seeds, "resume_state": args.resume_state,
              "budget": STEPS, "walkers": 20, "num_clusters": 40}
    jobs = []
    for seed in seeds:
        for cluster in clusters:
            ident = "seed{}_cluster_{:02d}".format(seed, cluster)
            output = root / ("seed_{}".format(seed)) / ("cluster_{:02d}".format(cluster))
            item = {"id": ident, "cluster": cluster, "seed": seed, "output_dir": str(output),
                    "cwd": str(REPO / "metamorph"), "log": str(root / "logs" / (ident + ".log")),
                    "status_path": str(root / "job_status" / (ident + ".json")),
                    "status": "pending", "logical_gpu": len(jobs) % args.num_gpus,
                    "budget": STEPS, "resume_state": str(output / "last_training_state.pt"),
                    "expected_files": [str(output / name) for name in ["config.yaml", "Unimal-v0.pt",
                        "Unimal-v0_results.json", "last_training_state.pt", "training_progress.json"]]}
            item["command"] = command_for(item, item["logical_gpu"], config)
            jobs.append(item)
    return {"schema": SCHEMA, "output_root": str(root), "configuration": config,
            "num_gpus": args.num_gpus, "per_gpu": args.per_gpu,
            "cuda_visible_devices": mask, "environment": environment(gpu=None), "jobs": jobs,
            "scheduling": "Independent cluster policies; next pending job uses the next free logical GPU slot. No distributed gradient synchronization."}


def fingerprint(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Required input must be a nonempty regular file: {}".format(path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def prepare_root(plan):
    root = Path(plan["output_root"])
    manifest = root / "parallel_rl_manifest.json"
    if root.exists() and not root.is_dir():
        raise ValueError("Output root is not a directory: {}".format(root))
    for name in ("parallel_rl_manifest.json", ".parallel_rl.lock", "logs", "job_status", "parallel_rl_status.json"):
        managed_path(root, root / name)
    if root.exists() and any(path.name != ".parallel_rl.lock" for path in root.iterdir()) and not manifest.is_file():
        raise ValueError("Nonempty output root is not managed by this launcher; choose a new output root")
    previous = json.loads(manifest.read_text()) if manifest.is_file() else None
    if previous:
        if plan["configuration"]["resume_state"] != "auto":
            raise ValueError("Existing managed runs require --resume-state auto")
        original = {key: value for key, value in previous.get("configuration", {}).items() if key != "resume_state"}
        requested = {key: value for key, value in plan["configuration"].items() if key != "resume_state"}
        if previous.get("schema") != SCHEMA or original != requested:
            raise ValueError("Existing run manifest differs (inputs/clusters/seeds/budget); choose a new output root")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".parallel_rl.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("Another launcher already owns this output root")
    try:
        paths = [Path(plan["configuration"]["vae_path"]) / "model.pt"]
        paths += [Path(plan["configuration"]["cluster_tar_dir"]) / ("latent_cluster40_{}.tar".format(cluster))
                  for cluster in plan["configuration"]["clusters"]]
        print("Verifying {} input fingerprints before launching any trainers...".format(len(paths)), flush=True)
        hashes = {str(path): fingerprint(path) for path in paths}
        if previous and previous.get("input_fingerprints") != hashes:
            raise ValueError("Input file hashes differ from this run's original inputs; refusing continuation")
        for name in ("logs", "job_status"):
            (root / name).mkdir(exist_ok=True)
        plan["input_fingerprints"] = hashes
        atomic_json(manifest, {key: value for key, value in plan.items() if key != "jobs"})
        return lock
    except BaseException:
        lock.close()
        raise


def read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object: {}".format(path))
    return value


def validate_artifacts(job):
    """Check final exports without importing Torch or unpickling checkpoints."""
    output = Path(job["output_dir"])
    paths = [managed_path(output, Path(path)) for path in job["expected_files"]]
    progress = read_object(output / "training_progress.json")
    if (progress.get("kind") != "evolution"
            or progress.get("completed_training_steps") != STEPS["actual_training_steps"]
            or progress.get("iteration") != STEPS["ppo_iterations"] - 1):
        raise ValueError("Final checkpoint does not contain the complete original budget")
    results = read_object(output / "Unimal-v0_results.json")
    if not results or "__env__" not in results:
        raise ValueError("Final reward export lacks environment statistics")
    pool = progress.get("pool_root")
    if not pool:
        raise ValueError("Final checkpoint is missing its matching morphology pool")
    pool = managed_path(output, Path(pool))
    for directory, extension in (("xml_step", ".xml"), ("unimal_pkl_recons_sample", ".pkl")):
        paths.extend(managed_path(output, pool / directory / str(progress["iteration"]) / (str(index) + extension))
                     for index in range(20))
    for name in ("Unimal-v0.pt", "last_training_state.pt"):
        path = output / name
        with zipfile.ZipFile(str(path)) as archive:
            names = archive.namelist()
            if not any(name.endswith("/data.pkl") for name in names) or not any(name.endswith("/version") for name in names):
                raise ValueError("Checkpoint is not a complete PyTorch ZIP archive: {}".format(path))
            bad = archive.testzip()
            if bad is not None:
                raise ValueError("Checkpoint ZIP CRC failed: {}: {}".format(path, bad))
    return {"files": {str(path.relative_to(output)): fingerprint(path) for path in paths},
            "progress": progress, "checkpoint_zip_crc_verified": True,
            "matching_pool_files": 40, "results_json_verified": True}


def check_job_output(job, resume, root):
    output = managed_path(root, Path(job["output_dir"]))
    if not output.exists():
        return False
    if not output.is_dir():
        raise ValueError("Job output is not a directory: {}".format(output))
    if not any(output.iterdir()):
        return False
    if resume != "auto":
        raise ValueError("Refusing nonempty output without automatic continuation: {}".format(output))
    state = managed_path(root, Path(job["resume_state"]))
    progress_file = managed_path(root, output / "training_progress.json")
    if not state.is_file() or not progress_file.is_file():
        raise ValueError("Nonempty job output lacks a complete continuation checkpoint; move it aside: {}".format(output))
    progress = read_object(progress_file)
    if progress.get("kind") != "evolution":
        raise ValueError("Continuation metadata is not an evolution checkpoint: {}".format(output))
    pool = progress.get("pool_root")
    if not pool or not below(Path(pool).resolve(), output.resolve()):
        raise ValueError("Continuation pool is outside this new job output; refusing to modify historical files: {}".format(output))
    managed_path(output, Path(pool))
    job["progress"] = progress
    marker_path = managed_path(root, output / "completion.json")
    if not marker_path.exists():
        # The final sidecar precedes entry-point model/reward exports. Even a
        # full-budget sidecar must run through the entry point after a crash.
        return False
    marker = read_object(marker_path)
    if (marker.get("schema") != "loki_parallel_rl_completion_v1" or marker.get("id") != job["id"]
            or marker.get("trainer_exit_code") != 0):
        raise ValueError("Invalid launcher completion marker: {}".format(marker_path))
    verified = validate_artifacts(job)
    if verified["files"] != marker.get("files"):
        raise ValueError("Completed artifacts changed since successful trainer exit: {}".format(output))
    job["artifact_validation"] = verified
    return True


def run(plan):
    root = Path(plan["output_root"])
    lock = prepare_root(plan)
    active, pending = {}, list(plan["jobs"])
    interrupted = [None]
    stopping_at = None
    old_handlers = {}

    def request_stop(signum, _frame):
        interrupted[0] = signum

    def save_job(job):
        atomic_json(managed_path(root, Path(job["status_path"])), job)

    def save_summary():
        counts = {name: sum(job["status"] == name for job in plan["jobs"])
                  for name in ("pending", "running", "complete", "failed", "cancelled")}
        atomic_json(root / "parallel_rl_status.json", {"schema": SCHEMA, "updated_unix": time.time(),
                    "controller_pid": os.getpid(), "counts": counts, "jobs": plan["jobs"],
                    "num_gpus": plan["num_gpus"], "per_gpu": plan["per_gpu"],
                    "cuda_visible_devices": plan["cuda_visible_devices"]})

    def signal_children(signum):
        for process, _job in active.values():
            # Do not poll/reap here: an exited unreaped direct child also pins
            # its PID/PGID while lingering workers receive TERM then KILL.
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            old_handlers[signum] = signal.signal(signum, request_stop)
        save_summary()
        while pending or active:
            if interrupted[0] is not None and stopping_at is None:
                stopping_at = time.monotonic()
                signal_children(signal.SIGTERM)
                for job in pending:
                    job.update(status="cancelled", error="Controller received signal {}".format(interrupted[0]), finished_unix=time.time())
                    save_job(job)
                pending.clear()
            if stopping_at is not None and time.monotonic() - stopping_at >= 20:
                signal_children(signal.SIGKILL)
            for pid, (process, job) in list(active.items()):
                if stopping_at is not None and time.monotonic() - stopping_at < 20:
                    # Keep even exited leaders unreaped throughout the grace
                    # period, so KILL still safely reaches their whole group.
                    continue
                code = process.poll()
                if code is None:
                    continue
                del active[pid]
                progress_file = Path(job["output_dir"]) / "training_progress.json"
                try:
                    progress = read_object(progress_file) if progress_file.is_file() else {}
                    missing = [path for path in job["expected_files"] if not Path(path).is_file()]
                    complete = progress.get("completed_training_steps", 0) == STEPS["actual_training_steps"]
                    success = code == 0 and not missing and complete
                    if success:
                        verified = validate_artifacts(job)
                        atomic_json(managed_path(root, Path(job["output_dir"]) / "completion.json"),
                                    {"schema": "loki_parallel_rl_completion_v1", "id": job["id"],
                                     "trainer_exit_code": 0, "verified_unix": time.time(), **verified})
                        job["artifact_validation"] = verified
                    job.update(status="complete" if success else "cancelled" if interrupted[0] else "failed",
                               exit_code=code, finished_unix=time.time(), progress=progress, missing_outputs=missing)
                    if not success:
                        job["error"] = "Trainer exit/output validation failed (exit {}, complete budget {})".format(code, complete)
                except (OSError, ValueError, zipfile.BadZipFile) as error:
                    job.update(status="failed", exit_code=code, finished_unix=time.time(), error=str(error))
                save_job(job)
            if interrupted[0] is None:
                for gpu in range(plan["num_gpus"]):
                    while pending and interrupted[0] is None and sum(job["logical_gpu"] == gpu for _process, job in active.values()) < plan["per_gpu"]:
                        job = pending.pop(0)
                        try:
                            if check_job_output(job, plan["configuration"]["resume_state"], root):
                                job.update(status="complete", reused_complete_output=True, finished_unix=time.time())
                                save_job(job)
                                continue
                            job["logical_gpu"] = gpu
                            job["command"] = command_for(job, gpu, plan["configuration"])
                            env = dict(os.environ)
                            env.update(plan["environment"])
                            with managed_path(root, Path(job["log"])).open("a", buffering=1) as log:
                                process = subprocess.Popen(job["command"], cwd=job["cwd"], env=env,
                                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            active[process.pid] = (process, job)
                            job.update(status="running", pid=process.pid, process_group=process.pid,
                                       started_unix=time.time())
                        except (OSError, ValueError, zipfile.BadZipFile) as error:
                            job.update(status="failed", finished_unix=time.time(), error=str(error))
                        save_job(job)
            save_summary()
            if pending or active:
                time.sleep(1)
        return 128 + interrupted[0] if interrupted[0] else (1 if any(job["status"] != "complete" for job in plan["jobs"]) else 0)
    except BaseException as error:
        for job in plan["jobs"]:
            if job["status"] in ("running", "pending"):
                job.update(status="failed", finished_unix=time.time(), error="Controller error: {}".format(error))
                save_job(job)
        save_summary()
        raise
    finally:
        # Exceptions must not leave this launcher's trainers running unattended.
        if active:
            signal_children(signal.SIGTERM)
            # Avoid reaping a leader before its remaining workers are killed.
            # This also prevents a recycled PGID from being targeted.
            time.sleep(20)
            signal_children(signal.SIGKILL)
        for process, _job in active.values():
            process.wait()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cluster-tar-dir", required=True, help="Explicit directory of the NEW clustering's latent_cluster40_N.tar files")
    parser.add_argument("--vae-path", default=str(REPO / "pretrained/vae_epoch191"), help="VAE directory containing model.pt")
    parser.add_argument("--output-root", required=True, help="New empty root, or this launcher's matching managed run for --resume-state auto")
    parser.add_argument("--clusters", nargs="+", default=["0-39"], help="Cluster indices, comma lists or inclusive ranges; default: 0-39")
    parser.add_argument("--seeds", nargs="+", default=["3429"], help="Evolution seeds (space/comma separated); default: 3429")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of already visible logical GPUs to use; default: 1 (no hardware detection)")
    parser.add_argument("--per-gpu", type=int, default=1, help="Independent concurrent trainers per GPU; default: 1; raise only after measuring memory")
    parser.add_argument("--resume-state", choices=["auto", "none"], default="auto", help="auto restores each job's full sidecar; none accepts only fresh outputs")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON argv/env/paths only; no files, subprocesses, CUDA or simulator initialization")
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        return run(plan)
    except (OSError, ValueError) as error:
        print("error: {}".format(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

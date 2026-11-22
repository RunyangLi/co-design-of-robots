"""Spawn-only VAE embedding workers; imports of Torch/CUDA stay inside workers.

Each logical GPU owns one persistent model and one ordered task queue. Input
batches are assigned by batch_index % num_gpus, independently of completion
timing. Only CPU NumPy arrays cross process boundaries. This module performs no
work when imported, including when the clustering CLI prints --help.
"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
import signal
import sys
import threading
import time


SEED_STRIDE = 1000003
MAX_PENDING_PER_GPU = 2
_WORKER = None


def rank_seed(base_seed, rank):
    return (int(base_seed) + SEED_STRIDE * rank) % (2 ** 32)


def cpu_budget(num_gpus, cpu_threads):
    if num_gpus < 2 or cpu_threads < num_gpus + 1:
        raise ValueError("Multi-GPU embedding requires at least num_gpus + 1 CPU threads")
    worker = cpu_threads // (num_gpus + 1)
    return {"parent_cpu_threads": cpu_threads - num_gpus * worker,
            "cpu_threads_per_worker": worker,
            "total_configured_cpu_threads": cpu_threads}


def strategy(num_gpus, batch_size, base_seed, cpu_threads):
    """Serializable parameters shared by provenance and execution receipts."""
    value = {
        "mode": "spawn_one_persistent_model_per_logical_gpu",
        "num_gpus": num_gpus,
        "logical_devices": ["cuda:{}".format(i) for i in range(num_gpus)],
        "batch_size_per_worker": batch_size,
        "assignment": "batch_index_mod_num_gpus; FIFO within each GPU",
        "max_pending_batches_per_gpu": MAX_PENDING_PER_GPU,
        "max_pending_batches_total": MAX_PENDING_PER_GPU * num_gpus,
        "parent_lookahead_batches": 1,
        "rank_seed_formula": "(base_seed + 1000003 * logical_gpu_rank) % 2**32",
        "rank_seeds": [rank_seed(base_seed, i) for i in range(num_gpus)],
        "posterior_sampling": "full VAE forward then SECOND posterior draw",
        "precision": "float32; no autocast",
        "single_gpu_bitwise_equivalent": False,
        "reproducibility": "Fixed GPU count, batch size, assignment, versions and hardware required; not a single-GPU RNG replay.",
        "parent_tar_scans_for_embedding": 1,
    }
    value.update(cpu_budget(num_gpus, cpu_threads))
    return value


def _initialize_worker(checkpoint, rank, seed, cpu_threads):
    global _WORKER
    started = time.monotonic()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(cpu_threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # Spawned workers should terminate normally when their parent cleans up.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    import random
    import numpy as np
    import torch
    from vae.model import Model_VAE
    from tools.util import D_TOKEN, N_TOKENS

    if not torch.cuda.is_available() or rank >= torch.cuda.device_count():
        raise ValueError("Embedding worker logical GPU {} is unavailable".format(rank))
    torch.cuda.set_device(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:{}".format(rank))
    model = Model_VAE(4, N_TOKENS, D_TOKEN, 32, 32, n_head=4, factor=8)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    _WORKER = {"model": model, "device": device, "rank": rank, "seed": seed,
               "initialization_seconds": time.monotonic() - started}


def _embed_cpu_batch(batch_index, values):
    """Return CPU results only, with identities checked again by the parent."""
    import numpy as np
    import torch
    from torch.nn.functional import one_hot
    from tools.util import (D_TOKEN, CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN,
                            THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS)

    if _WORKER is None:
        raise RuntimeError("Embedding worker has not been initialized")
    if (not isinstance(values, np.ndarray) or values.dtype != np.float32
            or values.ndim != 3 or tuple(values.shape[1:]) != (11, D_TOKEN)):
        raise ValueError("Worker requires a CPU float32 array shaped (batch, 11, 14)")
    started = time.monotonic()
    with torch.no_grad():
        x = torch.from_numpy(values).pin_memory().to(_WORKER["device"], non_blocking=True)
        x_con, x_cat, x_binary, x_depth = x.split(
            [CONTINUOUS_TOKEN, CATEGORY_TOKEN, BINARY_TOKEN, 1], dim=-1)
        classes = [THETA_CLASS, PHI_CLASS, JOINTX_CLASS, JOINTY_CLASS]
        categorical = torch.cat([one_hot(x_cat[:, :, i].long(), num_classes=classes[i])
                                 for i in range(CATEGORY_TOKEN)], dim=-1)
        x_num = torch.cat([x_con, categorical, x_binary], dim=-1)
        _, _, _, mu_z, logvar_z = _WORKER["model"](x_num, x_depth)
        latent = _WORKER["model"].VAE.reparameterize(mu_z, logvar_z)
        # The transfer synchronizes this result before publishing it. No CUDA
        # tensors, model objects or shared device storage are serialized.
        result = latent.detach().cpu().numpy().copy()
    if result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Worker produced nonfinite or non-float32 embeddings")
    return {"batch_index": batch_index, "rank": _WORKER["rank"],
            "pid": os.getpid(), "seed": _WORKER["seed"],
            "source_samples": len(values), "latents": result,
            "compute_seconds": time.monotonic() - started,
            "initialization_seconds": _WORKER["initialization_seconds"]}


class ParallelEmbeddingPool:
    """Bounded, deterministic dispatch with out-of-order CPU result delivery.

    A caller must use this as a context manager so consumer-side validation or
    I/O exceptions terminate outstanding workers too. SIGTERM is converted into
    a Python exception while the pool is active, allowing Slurm cancellation to
    take the same cleanup path. SIGKILL cannot be handled by Python.
    """
    def __init__(self, checkpoint, num_gpus, seed, cpu_threads):
        budget = cpu_budget(num_gpus, cpu_threads)
        self.checkpoint = str(checkpoint)
        self.num_gpus = num_gpus
        self.seed = seed
        self.cpu_threads = budget["cpu_threads_per_worker"]
        self.executors = []
        self.pending = {}
        self.previous_sigterm = None
        self.sigterm_installed = False
        self.stats = [{"rank": rank, "device": "cuda:{}".format(rank),
                       "seed": rank_seed(seed, rank), "batches": 0,
                       "submitted_batches": 0,
                       "source_samples": 0, "accepted_rows": 0,
                       "compute_seconds": 0.0, "initialization_seconds": None,
                       "pid": None} for rank in range(num_gpus)]

    @staticmethod
    def _terminate_signal(signum, _frame):
        raise InterruptedError("Parallel embedding interrupted by signal {}".format(signum))

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self.previous_sigterm = signal.signal(signal.SIGTERM, self._terminate_signal)
            self.sigterm_installed = True
        try:
            context = multiprocessing.get_context("spawn")
            for rank in range(self.num_gpus):
                self.executors.append(ProcessPoolExecutor(
                    max_workers=1, mp_context=context,
                    initializer=_initialize_worker,
                    initargs=(self.checkpoint, rank, rank_seed(self.seed, rank), self.cpu_threads)))
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def _collect(self):
        done, _ = wait(tuple(self.pending), return_when=FIRST_COMPLETED)
        results = []
        # Sorting only simultaneous completions makes log order stable where
        # possible; writing rows never depends on this order.
        for future in sorted(done, key=lambda item: self.pending[item]["batch_index"]):
            metadata = self.pending.pop(future)
            result = future.result()
            rank = metadata["rank"]
            if (result.get("batch_index") != metadata["batch_index"]
                    or result.get("rank") != rank
                    or result.get("source_samples") != metadata["source_samples"]
                    or result.get("seed") != rank_seed(self.seed, rank)):
                raise ValueError("Embedding worker result identity differs from submitted batch")
            row = self.stats[rank]
            if row["pid"] is not None and row["pid"] != result["pid"]:
                raise ValueError("Embedding worker PID changed within one rank")
            row.update(pid=result["pid"], initialization_seconds=result["initialization_seconds"])
            row["batches"] += 1
            row["source_samples"] += result["source_samples"]
            row["accepted_rows"] += metadata["row_stop"] - metadata["row_start"]
            row["compute_seconds"] += result["compute_seconds"]
            results.append((metadata, result["latents"]))
        return results

    def results(self, batches):
        """Batches contain CPU values and parent-owned key/row metadata."""
        for batch in batches:
            rank = batch["batch_index"] % self.num_gpus
            while sum(item["rank"] == rank for item in self.pending.values()) >= MAX_PENDING_PER_GPU:
                yield from self._collect()
            metadata = {key: value for key, value in batch.items() if key != "values"}
            metadata["rank"] = rank
            future = self.executors[rank].submit(_embed_cpu_batch, batch["batch_index"], batch["values"])
            self.pending[future] = metadata
            self.stats[rank]["submitted_batches"] += 1
        while self.pending:
            yield from self._collect()

    def __exit__(self, exc_type, _exc_value, _traceback):
        abort = exc_type is not None or bool(self.pending)
        cleanup_errors = []
        try:
            if self.sigterm_installed:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if abort:
                for future in self.pending:
                    future.cancel()
                # Python 3.8 has no public terminate_workers API. Pin these
                # executor-owned Process objects before shutdown clears them.
                processes = [process for executor in self.executors
                             for process in list((getattr(executor, "_processes", None) or {}).values())]
                for process in processes:
                    try:
                        if process.is_alive():
                            process.terminate()
                    except (OSError, ValueError) as error:
                        cleanup_errors.append(str(error))
                deadline = time.monotonic() + 5
                for process in processes:
                    try:
                        process.join(timeout=max(0, deadline - time.monotonic()))
                        if process.is_alive():
                            process.kill()
                    except (OSError, ValueError) as error:
                        cleanup_errors.append(str(error))
                deadline = time.monotonic() + 5
                for process in processes:
                    try:
                        process.join(timeout=max(0, deadline - time.monotonic()))
                    except (OSError, ValueError) as error:
                        cleanup_errors.append(str(error))
            for executor in self.executors:
                try:
                    executor.shutdown(wait=True)
                except Exception as error:
                    cleanup_errors.append(str(error))
        finally:
            if self.sigterm_installed:
                signal.signal(signal.SIGTERM, self.previous_sigterm)
            self.pending.clear()
        if cleanup_errors:
            message = "Parallel worker cleanup reported: " + "; ".join(cleanup_errors)
            if exc_type is None:
                raise RuntimeError(message)
            print(message, file=sys.stderr, flush=True)
        return False

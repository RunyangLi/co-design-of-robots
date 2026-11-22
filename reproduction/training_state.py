"""PPO recovery at rollout boundaries; simulator episodes reset after recovery."""
import json
import os
from pathlib import Path
import random
import shutil
import time
import copy
import warnings

import numpy as np
import torch
import cloudpickle


def _vec_normalize(env):
    """Find the owner of normalization state, avoiding wrapper __getattr__."""
    visited = set()
    while env is not None and id(env) not in visited:
        visited.add(id(env))
        attributes = getattr(env, "__dict__", {})
        if all(name in attributes for name in ["ob_rms", "ret_rms", "ret", "training"]):
            return env
        env = attributes.get("venv")
    return None


def _normalization_state(env):
    normalizer = _vec_normalize(env)
    if normalizer is None:
        return None
    return {
        "format": "loki_vec_normalize_state_v1",
        "ob_rms": normalizer.ob_rms, "ret_rms": normalizer.ret_rms,
        "ret": normalizer.ret.copy(), "training": bool(normalizer.training),
        "gamma": normalizer.gamma, "epsilon": normalizer.epsilon,
        "clipob": normalizer.clipob, "cliprew": normalizer.cliprew,
        "episode_ret_restore_policy": "zero_after_simulator_episode_reset",
    }


def _restore_normalization(trainer, state):
    normalizer = _vec_normalize(trainer.envs)
    saved = state.get("vec_normalize_state")
    if saved is not None:
        if saved.get("format") != "loki_vec_normalize_state_v1" or normalizer is None:
            raise ValueError("Checkpoint VecNormalize state is incompatible with the environment")
        for name in ["gamma", "epsilon", "clipob", "cliprew"]:
            if getattr(normalizer, name) != saved[name]:
                raise ValueError("VecNormalize configuration differs for " + name)
        normalizer.ob_rms = copy.deepcopy(saved["ob_rms"])
        normalizer.ret_rms = copy.deepcopy(saved["ret_rms"])
        normalizer.training = bool(saved["training"])
        # The simulator itself restarts at reset(). Carrying old discounted
        # episode returns into these new episodes would corrupt ret_rms.
        normalizer.ret = np.zeros_like(normalizer.ret)
        trainer._reproduction_normalization_restore = {
            "source": "checkpoint_vec_normalize_state",
            "reward_running_statistics_restored": True,
            "episode_ret": "reset_to_zero_for_new_simulator_episodes",
            "training": normalizer.training}
    elif normalizer is not None:
        normalizer.ret = np.zeros_like(normalizer.ret)
        trainer._reproduction_normalization_restore = {
            "source": "legacy_checkpoint_missing_vec_normalize_state",
            "reward_running_statistics_restored": False,
            "episode_ret": "reset_to_zero_for_new_simulator_episodes"}
        if normalizer.ret_rms is not None:
            message = ("Legacy PPO checkpoint does not contain VecNormalize.ret_rms. "
                       "Historical reward-return normalization cannot be recovered losslessly; "
                       "newly initialized reward running statistics are retained. "
                       "Observation statistics, model and optimizer are restored, but this "
                       "is not an equivalent reward-normalization continuation.")
            trainer._reproduction_normalization_restore["warning"] = message
            warnings.warn(message, RuntimeWarning, stacklevel=2)


def identity(cfg):
    return {"task": cfg.ENV.TASK, "model": cfg.MODEL.dump(),
            "ppo": {key: getattr(cfg.PPO, key) for key in [
                "MAX_STATE_ACTION_PAIRS", "NUM_ENVS", "TIMESTEPS", "EPOCHS",
                "BATCH_SIZE", "BASE_LR", "GAMMA", "GAE_LAMBDA", "CLIP_EPS"]}}


def load_requested(path, cfg, kind):
    if not path:
        return None
    actual = Path(cfg.OUT_DIR) / "last_training_state.pt" if path == "auto" else Path(path)
    if not actual.is_file():
        if path == "auto":
            return None
        raise FileNotFoundError(str(actual))
    state = torch.load(str(actual), map_location="cpu", weights_only=False)
    if state.get("format") != "loki_reproduction_ppo_state_v1" or state["kind"] != kind:
        raise ValueError("Incompatible PPO continuation state: " + str(actual))
    if state["identity"] != identity(cfg):
        raise ValueError("PPO configuration differs from the saved continuation state")
    if kind == "evolution":
        cfg.LOKI.INIT_DIR = state["pool_root"]
        cfg.LOKI.RESUME_ITER = state["iteration"]
        cfg.PPO.CHECKPOINT_PATH = ""
    print("Resuming PPO state after iteration {}: {}".format(state["iteration"], actual), flush=True)
    return state


def restore(trainer, state):
    if state is None:
        return
    from importlib import import_module
    module = import_module(trainer.__class__.__module__)
    trainer.actor_critic.load_state_dict(state["model_state"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer_state"])
    module.set_ob_rms(trainer.envs, state["ob_rms"])
    _restore_normalization(trainer, state)
    statistics = cloudpickle.loads(state["statistics_blob"])
    for name, value in statistics.items():
        setattr(trainer, name, value)
    mode = state.get("actor_critic_training")
    mode_source = "checkpoint_actor_critic_training"
    if mode is None:
        mode_source = "legacy_keep_constructed_mode"
        replacements = statistics.get("worst_agents_log", {})
        if state.get("kind") == "evolution" and isinstance(replacements, dict) and any(replacements.values()):
            # The upstream candidate evaluator calls actor_critic.eval(), and
            # PPO never switches it back. Actual replacement records establish
            # that this transition occurred before the legacy checkpoint.
            mode = False
            mode_source = "legacy_eval_inferred_from_recorded_pool_replacements"
    if mode is not None:
        if not isinstance(mode, bool):
            raise ValueError("actor_critic_training must be a boolean")
        trainer.actor_critic.train(mode)
    trainer._reproduction_actor_mode_restore = {
        "training": bool(trainer.actor_critic.training), "source": mode_source}
    print("Restored actor mode: {} ({})".format(
        "train" if trainer.actor_critic.training else "eval", mode_source), flush=True)
    trainer._reproduction_start_iter = state["iteration"] + 1
    trainer._reproduction_rng = state["rng"]


def restore_rng_once(trainer):
    state = getattr(trainer, "_reproduction_rng", None)
    if state is None:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    device = torch.device(getattr(trainer, "device", "cpu"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is required to restore this trainer's device RNG")
        current = state.get("cuda_current")
        legacy = state.get("cuda", [])
        if current is not None:
            # The policy may move to another allocated logical GPU on resume.
            # Its RNG stream follows the trainer, not the old device number.
            torch.cuda.set_rng_state(current, device=device)
        elif legacy:
            index = device.index if device.index is not None else torch.cuda.current_device()
            if len(legacy) == 1:
                torch.cuda.set_rng_state(legacy[0], device=device)
            elif index < len(legacy):
                warnings.warn(
                    "Legacy checkpoint stores RNG for every visible GPU without the policy's source device. "
                    "Restoring the current logical index; remapping legacy policies across GPUs is not an exact RNG replay.",
                    RuntimeWarning, stacklevel=2)
                torch.cuda.set_rng_state(legacy[index], device=device)
            else:
                raise ValueError("Cannot map legacy multi-device CUDA RNG to this logical GPU")
    del trainer._reproduction_rng


def _capture_rng(trainer):
    device = torch.device(getattr(trainer, "device", "cpu"))
    current = None
    if device.type == "cuda" and torch.cuda.is_initialized():
        current = torch.cuda.get_rng_state(device=device)
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": [],
            "cuda_current": current, "cuda_source_device": str(device),
            "cuda_restore_policy": "restore_policy_stream_on_current_trainer_device"}


def save(trainer, cfg, iteration, kind):
    from importlib import import_module
    module = import_module(trainer.__class__.__module__)
    output = Path(cfg.OUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    pool_root = None
    if kind == "evolution":
        xml_base = Path(cfg.ENV.WALKER_DIR) / "xml_step"
        pool_iteration = getattr(trainer, "_reproduction_pool_iteration", 0)
        pool_root = output / "reproduction_pool" / str(iteration)
        for source_name in ["xml_step", "unimal_pkl_recons_sample"]:
            source = Path(cfg.ENV.WALKER_DIR) / source_name / str(pool_iteration)
            destination = pool_root / source_name / str(iteration)
            destination.mkdir(parents=True, exist_ok=True)
            for name in cfg.ENV.WALKERS:
                suffix = ".xml" if source_name == "xml_step" else ".pkl"
                shutil.copy2(str(source / (name + suffix)), str(destination / (name + suffix)))
    names = ["train_meter", "reward_tracker", "mean_ep_rews", "mean_pos", "mean_vel",
             "mean_metric", "worst_agents_log"]
    state = {"format": "loki_reproduction_ppo_state_v1", "kind": kind,
             "identity": identity(cfg), "iteration": int(iteration),
             "model_state": trainer.actor_critic.state_dict(),
             "actor_critic_training": bool(trainer.actor_critic.training),
             "optimizer_state": trainer.optimizer.state_dict(),
             "ob_rms": module.get_ob_rms(trainer.envs),
             "vec_normalize_state": _normalization_state(trainer.envs),
             "statistics_blob": cloudpickle.dumps({name: getattr(trainer, name) for name in names if hasattr(trainer, name)}),
             "rng": _capture_rng(trainer),
             "pool_root": None if pool_root is None else str(pool_root.resolve()),
             "saved_unix": time.time(), "simulator_restart": "episode reset after recovery"}
    target = output / "last_training_state.pt"
    temporary = target.with_name(target.name + ".tmp")
    torch.save(state, str(temporary))
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(target))
    summary = {key: state[key] for key in ["format", "kind", "iteration", "saved_unix", "simulator_restart", "pool_root", "actor_critic_training"]}
    if hasattr(trainer, "_reproduction_actor_mode_restore"):
        summary["actor_mode_restore"] = trainer._reproduction_actor_mode_restore
    if hasattr(trainer, "_reproduction_normalization_restore"):
        summary["normalization_restore"] = trainer._reproduction_normalization_restore
    summary["reward_normalization_state_saved"] = state["vec_normalize_state"] is not None
    summary["completed_training_steps"] = (iteration + 1) * cfg.PPO.TIMESTEPS * cfg.PPO.NUM_ENVS
    rewards = (trainer.train_meter.mean_ep_rews.get("reward", []) if hasattr(trainer, "train_meter")
               else trainer.mean_ep_rews.get("reward", []))
    summary["reward_curve"] = [float(value) for value in rewards if np.isfinite(value)]
    summary["mean_reward"] = (float(np.mean(summary["reward_curve"][-100:]))
                              if summary["reward_curve"] else None)
    meta = output / "training_progress.json"
    meta_tmp = meta.with_name(meta.name + ".tmp")
    meta_tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(str(meta_tmp), str(meta))
    if pool_root is not None:
        for previous in pool_root.parent.iterdir():
            if previous != pool_root and previous.is_dir() and previous.name.isdigit():
                shutil.rmtree(str(previous))

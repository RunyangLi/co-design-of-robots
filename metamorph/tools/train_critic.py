"""Train one PPO policy and critic on a given set of bodies (no pool evolution).

Same training as tools/train_ppo.py, plus two records the surrogate work needs:
  episodes.jsonl            one row per finished episode (the meters keep only the
                            last 10 per body)
  snapshots/iter_NNNNNN.pt  [actor_critic, ob_rms] at every checkpoint (LOG_PERIOD)
                            and at the end of each run segment, with the
                            reward-normalisation statistics next to it. Critic
                            outputs are in normalised-return units, so they are not
                            comparable across snapshots without them.

Two options make the critic see more bodies than a fixed list (cfg.CRITIC):
  ROTATE_*          train on a moving window of ENV.WALKERS
  ATTRIBUTE_JITTER  a randomly scaled variant of the body at every reset
"""
import json
import os

import numpy as np
import torch
import wandb

import train_ppo  # sibling script; importing it does not start training
# set_ob_rms: reproduction.training_state.restore looks it up in the trainer's module
from metamorph.algos.ppo.envs import get_ob_rms, get_vec_normalize, set_ob_rms
from metamorph.algos.ppo.ppo_original import PPO
from metamorph.config import cfg, dump_cfg
from metamorph.utils import file as fu
from metamorph.utils import sample as su


def _iteration(line):
    try:
        return json.loads(line)["iteration"]
    except (ValueError, KeyError):
        return None  # a row cut short by a crash


class EpisodeLog:
    """Append every finished episode to a JSONL file by wrapping envs.step."""

    def __init__(self, path, start_iter, timesteps, num_envs):
        self.start_iter, self.timesteps, self.num_envs, self.calls = start_iter, timesteps, num_envs, 0
        kept = []
        if os.path.exists(path):
            # A resumed run repeats the iterations after the saved state: drop their rows.
            with open(path) as stream:
                for line in stream:
                    iteration = _iteration(line)
                    if iteration is not None and iteration < start_iter:
                        kept.append(line if line.endswith("\n") else line + "\n")
        with open(path + ".tmp", "w") as stream:
            stream.writelines(kept)
        os.replace(path + ".tmp", path)
        self.stream = open(path, "a")

    def attach(self, envs):
        step = envs.step

        def logged_step(action):
            result = step(action)
            self.record(result[3])
            return result
        envs.step = logged_step

    def record(self, infos):
        iteration = self.start_iter + self.calls // self.timesteps
        self.calls += 1
        env_steps = (self.start_iter * self.timesteps + self.calls) * self.num_envs
        for index, info in enumerate(infos):
            if "episode" in info:
                self.stream.write(json.dumps({
                    "iteration": iteration, "env_steps": env_steps, "env": index,
                    "name": info["name"], "r": float(info["episode"]["r"]),
                    "l": int(info["episode"]["l"]), "timeout": "timeout" in info}) + "\n")
        if self.calls % self.timesteps == 0:
            self.stream.flush()

    def close(self):
        self.stream.close()


def save_snapshot(trainer, iteration):
    folder = os.path.join(cfg.OUT_DIR, "snapshots")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, "iter_{:06d}".format(iteration))
    # Written under a temporary name: a scoring job may be waiting for the file.
    torch.save([trainer.actor_critic, get_ob_rms(trainer.envs)], stem + ".pt.tmp")
    os.replace(stem + ".pt.tmp", stem + ".pt")
    norm = get_vec_normalize(trainer.envs)
    with open(stem + ".json.tmp", "w") as stream:
        json.dump({"iteration": iteration, "env_steps": trainer.env_steps_done(iteration),
                   "ret_rms_mean": float(norm.ret_rms.mean), "ret_rms_var": float(norm.ret_rms.var),
                   "ret_rms_count": float(norm.ret_rms.count), "epsilon": float(norm.epsilon),
                   "cliprew": float(norm.cliprew), "gamma": float(norm.gamma)}, stream, indent=2)
    os.replace(stem + ".json.tmp", stem + ".json")  # the .json appears last
    print("Saved snapshot: " + stem + ".pt", flush=True)


def start_from_snapshot(trainer, path):
    """Continue from a snapshot of another run (weights and normalisation), on this run's bodies."""
    model, ob_rms = torch.load(path, map_location="cpu", weights_only=False)
    trainer.actor_critic.load_state_dict(model.state_dict(), strict=True)
    set_ob_rms(trainer.envs, ob_rms)
    with open(os.path.splitext(path)[0] + ".json") as stream:
        saved = json.load(stream)
    norm = get_vec_normalize(trainer.envs)
    # The critic's outputs are in units of the reward normalisation it was trained with.
    norm.ret_rms.mean = np.asarray(saved["ret_rms_mean"], dtype="float64")
    norm.ret_rms.var = np.asarray(saved["ret_rms_var"], dtype="float64")
    norm.ret_rms.count = saved["ret_rms_count"]
    print("Started from snapshot: " + path, flush=True)


def active_bodies(iteration):
    """Indices into ENV.WALKERS that are trained on in this iteration."""
    total, period = len(cfg.ENV.WALKERS), cfg.CRITIC.ROTATE_PERIOD
    if period <= 0:
        return list(range(total))
    block = total // cfg.CRITIC.ROTATE_GROUPS
    start = (iteration // period) * cfg.CRITIC.ROTATE_SHIFT
    return [group * block + (start + offset) % block
            for group in range(cfg.CRITIC.ROTATE_GROUPS) for offset in range(cfg.CRITIC.ROTATE_ACTIVE)]


def check_rotation():
    if cfg.CRITIC.ROTATE_PERIOD <= 0:
        return
    total, groups = len(cfg.ENV.WALKERS), cfg.CRITIC.ROTATE_GROUPS
    if groups < 1 or total % groups or not 0 < cfg.CRITIC.ROTATE_ACTIVE <= total // groups or cfg.CRITIC.ROTATE_SHIFT < 0:
        raise SystemExit("CRITIC.ROTATE_*: {} bodies do not split into {} equal groups with {} in use".format(
            total, groups, cfg.CRITIC.ROTATE_ACTIVE))
    if cfg.ENV.TASK_SAMPLING != "balanced_replay_buffer":
        raise SystemExit("CRITIC.ROTATE_PERIOD needs ENV.TASK_SAMPLING balanced_replay_buffer")


class CriticPPO(PPO):
    """PPO that can train on a moving window of the bodies and keeps every checkpoint."""

    def save_sampled_agent_seq(self, cur_iter):
        before_training = not hasattr(self, "_reproduction_last_iter")  # the call that opens train()
        if not before_training:
            self._checkpoint_iter = cur_iter
        if cfg.CRITIC.ROTATE_PERIOD <= 0:
            return super().save_sampled_agent_seq(cur_iter)
        # The simulator workers re-read sampling.json at the last step of an iteration,
        # before the trainer has written the next one. So the list written after
        # iteration N is used in iteration N + 2, and the list written before training
        # in the first two iterations of this run.
        used_in = getattr(self, "_reproduction_start_iter", 0) if before_training else cur_iter + 2
        active = active_bodies(used_in)
        window = used_in // cfg.CRITIC.ROTATE_PERIOD
        if window != getattr(self, "_rotation_window", None):
            self._rotation_window = window
            print("Bodies in use from iteration {}: window {} ({} of {}), e.g. {}".format(
                used_in, window, len(active), len(cfg.ENV.WALKERS),
                " ".join(cfg.ENV.WALKERS[index] for index in active[:cfg.CRITIC.ROTATE_ACTIVE])), flush=True)
        # Same balancing as the parent class: bodies with short episodes are drawn
        # more often. A body that has not run yet counts as a typical one.
        meters = self.train_meter.agent_meters
        lengths = np.array([np.mean(meters[cfg.ENV.WALKERS[index]].ep_len)
                            if len(meters[cfg.ENV.WALKERS[index]].ep_len) else np.nan for index in active])
        known = np.isfinite(lengths)
        average = float(lengths[known].mean()) if known.any() else 100.0
        if used_in < 30 or not known.any():
            lengths = np.full(len(active), 1000.0)
        else:
            lengths[~known] = np.median(lengths[known])
        probs = np.power(1000.0 / lengths, cfg.TASK_SAMPLING.PROB_ALPHA)
        size = int(cfg.PPO.TIMESTEPS / average * cfg.PPO.NUM_ENVS * 100)
        tasks = np.random.choice(active, size=size, p=probs / probs.sum())
        fu.save_json([int(index) for index in tasks], os.path.join(cfg.OUT_DIR, "sampling.json"))

    def save_model(self, path=None):
        super().save_model(path)
        # train() saves the model at every checkpoint; keep a copy of each.
        if path is None and getattr(self, "_checkpoint_iter", None) is not None:
            save_snapshot(self, self._checkpoint_iter)


def main():
    args = train_ppo.parse_args()
    cfg.merge_from_file(args.cfg_file)
    cfg.merge_from_list(args.opts)
    train_ppo.set_cfg_options()
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    from reproduction.startup_options import apply_startup_options
    apply_startup_options(cfg.OUT_DIR)
    wandb.init(project="LOKI", name=cfg.OUT_DIR)
    dump_cfg()

    device = torch.device(cfg.DEVICE)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    su.set_seed(cfg.RNG_SEED)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
        torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.set_num_threads(1)

    check_rotation()
    trainer = CriticPPO()
    from reproduction import training_state
    state = training_state.load_requested(args.resume_state, cfg, "finetune")
    training_state.restore(trainer, state)
    if cfg.CRITIC.INIT_SNAPSHOT and state is None:
        start_from_snapshot(trainer, cfg.CRITIC.INIT_SNAPSHOT)
    log = EpisodeLog(os.path.join(cfg.OUT_DIR, "episodes.jsonl"),
                     getattr(trainer, "_reproduction_start_iter", 0), cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS)
    log.attach(trainer.envs)
    try:
        trainer.train()
    finally:
        log.close()
    last_iter = getattr(trainer, "_reproduction_last_iter", -1)
    if last_iter >= 0:
        save_snapshot(trainer, last_iter)
    trainer.save_rewards(hparams=train_ppo.get_hparams())
    PPO.save_model(trainer)  # the snapshot of the last iteration is written just above
    trainer.envs.close()  # stop the simulator workers before the interpreter exits


if __name__ == "__main__":
    main()

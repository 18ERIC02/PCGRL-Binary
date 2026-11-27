"""Run the existing SB3 collect/train lifecycle with post-update checkpoints."""
import csv
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from pcgrl_checkpoint import (
    digest, load_checkpoint, optimizer_steps, restore_rng, runtime_state, save_checkpoint, signatures,
)
from pcgrl_config import BUDGET, REVIEW_STEPS, fingerprint, logical_hash, scheduled_checkpoint
from pcgrl_development import review
from pcgrl_runtime_io import append_json, guard, memory, now, read_json, stop_tokens, Telemetry, write_json
from wide_cnn2 import make_wide_cnn2_env, WideCnn2Policy
from policies import policy_metadata

ROLLOUT_FIELDS = ("observations", "actions", "rewards", "episode_starts",
                  "returns", "advantages", "values", "log_probs")


class EpisodeStream(BaseCallback):
    def __init__(self, session, trainer):
        super().__init__()
        self.session = session
        self.trainer = trainer

    def _on_step(self):
        self.trainer["episode_returns"] += self.locals["rewards"]
        self.trainer["episode_lengths"] += 1
        for rank in np.flatnonzero(self.locals["dones"]):
            info = dict(self.locals["infos"][rank])
            info.pop("terminal_observation", None)
            append_json(self.session / "episodes.jsonl", {
                "timesteps": self.num_timesteps, "env": int(rank), "info": info,
                "reward": float(self.trainer["episode_returns"][rank]),
                "steps": int(self.trainer["episode_lengths"][rank]),
            })
            self.trainer["episode_returns"][rank] = 0
            self.trainer["episode_lengths"][rank] = 0
        if self.n_calls % 32 == 0:
            guard()
        return True


def setup(vec, cfg, session, run_path, checkpoint):
    n_envs = cfg["n_envs"]
    if checkpoint is None:
        adam = dict(cfg["adam"], betas=tuple(cfg["adam"]["betas"]))
        model = PPO(WideCnn2Policy, vec, seed=cfg["seed"], device=cfg["device"], **cfg["ppo"],
                    policy_kwargs={"optimizer_class": torch.optim.Adam, "optimizer_kwargs": adam})
        trainer = {"rounds": 0, "episode_returns": np.zeros(n_envs, dtype=np.float64),
                   "episode_lengths": np.zeros(n_envs, dtype=np.int64), "reviews_done": []}
    else:
        model, state, marker = load_checkpoint(run_path, checkpoint, cfg, vec)
        trainer = state["trainer"]
    model.set_logger(configure(str(session / "sb3"), ["csv"]))
    _, callback = model._setup_learn(BUDGET - model.num_timesteps, EpisodeStream(session, trainer),
                                     reset_num_timesteps=checkpoint is None, progress_bar=False)
    callback.on_training_start(locals(), globals())
    if checkpoint is not None:
        restore_rng(state["rng"])
        if signatures(model, runtime_state(model, trainer)) != marker["signatures"]:
            raise RuntimeError("Restored semantic state differs from committed checkpoint")
    elif model.num_timesteps != 0 or model.policy.optimizer.state:
        raise RuntimeError("Fresh run must start at zero with empty Adam state")
    if model._total_timesteps != BUDGET or model.n_envs != n_envs:
        raise RuntimeError("Unexpected learner budget")
    for name, expected in cfg["ppo"].items():
        actual = getattr(model, name)
        if name in ("clip_range", "clip_range_vf"):
            actual = actual(1.0)
        if actual != expected:
            raise RuntimeError(f"Learner PPO setting differs: {name}")
    metadata = policy_metadata(model.policy)
    if metadata["parameters_used_by_ppo"] != 782153 or metadata["unused_aux_q_parameters"] != 0:
        raise RuntimeError("Unexpected network parameter count")
    for env in vec.envs:
        core = env.unwrapped
        if (core._max_changes, core._max_iterations) != (39, 7644):
            raise RuntimeError("Unexpected Binary edit or iteration limit")
    write_json(session / "initial_state.json", {
        "pid": os.getpid(), "resumed": checkpoint is not None, "source_checkpoint": checkpoint,
        "signatures": signatures(model, runtime_state(model, trainer)), "policy": metadata,
        "config_hash": logical_hash(cfg), "fingerprint": fingerprint(),
    }, exclusive=True)
    return model, trainer, callback


def update(model, vec, callback, trainer, cfg):
    guard()
    torch.cuda.synchronize()
    start = time.perf_counter()
    n_steps = cfg["ppo"]["n_steps"]
    if not model.collect_rollouts(vec, callback, model.rollout_buffer, n_rollout_steps=n_steps):
        raise RuntimeError("Partial rollout")
    torch.cuda.synchronize()
    rollout_seconds = time.perf_counter() - start
    buffer = {field: getattr(model.rollout_buffer, field) for field in ROLLOUT_FIELDS}
    if not all(np.isfinite(array).all() for array in buffer.values()):
        raise FloatingPointError("Nonfinite rollout")
    rollout_sha = digest(buffer)
    model._update_current_progress_remaining(model.num_timesteps, BUDGET)
    before = optimizer_steps(model)
    start = time.perf_counter()
    model.train()
    torch.cuda.synchronize()
    update_seconds = time.perf_counter() - start
    after = optimizer_steps(model)
    if after - before != 16 or len(model.policy.optimizer.state) != len(list(model.policy.parameters())):
        raise RuntimeError("Expected 16 Adam updates for every parameter tensor")
    if any(p.grad is None or not torch.isfinite(p).all() or not torch.isfinite(p.grad).all()
           for p in model.policy.parameters()):
        raise FloatingPointError("Missing or nonfinite parameter gradient")
    trainer["rounds"] += 1
    values = {key: float(value) for key, value in model.logger.name_to_value.items()
              if key.startswith("train/") and np.isscalar(value)}
    if not all(math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Nonfinite PPO training metric")
    return {"round": trainer["rounds"], "timesteps": model.num_timesteps, "epochs": model._n_updates,
            "optimizer_steps": after, "rollout_seconds": rollout_seconds, "update_seconds": update_seconds,
            "training_fps": cfg["n_envs"] * n_steps / (rollout_seconds + update_seconds),
            "rollout_sha256": rollout_sha, "cuda_peak_allocated": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved": torch.cuda.max_memory_reserved(), **values}


def run(run_path, metadata, session, checkpoint, validation_limit):
    cfg = metadata["config"]
    if metadata["validation"] != (validation_limit is not None) or (
            validation_limit is not None and not 1 <= validation_limit <= 16):
        raise ValueError("Validation requires an explicit cap of at most 16 PPO updates")
    accepted = set(read_json(session / "session.json")["acknowledged_stop_tokens"])
    controls = (run_path / "control", Path(metadata["campaign"]) / "control")

    def stopped():
        return bool(set(stop_tokens(controls)) - accepted)

    telemetry = Telemetry(session).start()
    vec = None
    started = time.perf_counter()
    try:
        guard()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        torch.set_num_threads(cfg["learner_torch_threads"])
        torch.cuda.reset_peak_memory_stats()
        vec = DummyVecEnv([make_wide_cnn2_env for _ in range(cfg["n_envs"])])
        model, trainer, callback = setup(vec, cfg, session, run_path, checkpoint)
        last_checkpoint = checkpoint or str(save_checkpoint(run_path, model, trainer, cfg, "initial"))
        init_seconds = time.perf_counter() - started
        initial_round = trainer["rounds"]
        with (session / "updates.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = None
            while not stopped():
                step = model.num_timesteps
                if not metadata["validation"] and step in REVIEW_STEPS and step not in trainer["reviews_done"]:
                    before = signatures(model, runtime_state(model, trainer))
                    complete, folder = review(model, run_path, cfg, stopped)
                    if before != signatures(model, runtime_state(model, trainer)):
                        raise RuntimeError("Development review changed learner state")
                    append_json(session / "events.jsonl", {"event": "development_review", "step": step,
                                                          "complete": complete, "folder": folder})
                    if complete:
                        trainer["reviews_done"].append(step)
                        if step != BUDGET:
                            last_checkpoint = str(save_checkpoint(run_path, model, trainer, cfg, "development_review_complete"))
                    if stopped():
                        break
                if step == BUDGET or (validation_limit is not None and trainer["rounds"] - initial_round >= validation_limit):
                    break
                row = update(model, vec, callback, trainer, cfg)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                model.logger.dump(model.num_timesteps)
                if scheduled_checkpoint(model.num_timesteps):
                    last_checkpoint = str(save_checkpoint(run_path, model, trainer, cfg, "periodic_post_update"))
                write_json(session / "status.json", {"state": "RUNNING", "pid": os.getpid(), "utc": now(),
                           "timesteps": model.num_timesteps, "last_committed_checkpoint": last_checkpoint})
                print(f"update={trainer['rounds']} timesteps={model.num_timesteps} "
                      f"loss={row['train/loss']:.6f} fps={row['training_fps']:.1f}", flush=True)
        complete = model.num_timesteps == BUDGET and BUDGET in trainer["reviews_done"]
        reason = "complete" if complete else ("safe_stop" if stopped() else "validation_limit")
        last_checkpoint = str(save_checkpoint(run_path, model, trainer, cfg, reason))
        result = {"state": "COMPLETE" if complete else "STOPPED", "reason": reason, "utc": now(),
                  "pid": os.getpid(), "timesteps": model.num_timesteps, "rounds": trainer["rounds"],
                  "checkpoint": last_checkpoint, "init_seconds": init_seconds,
                  "wall_seconds": time.perf_counter() - started, "telemetry": telemetry.summary(),
                  "process_memory": memory(os.getpid()), "cuda_peak_allocated": torch.cuda.max_memory_allocated(),
                  "cuda_peak_reserved": torch.cuda.max_memory_reserved(),
                  "signatures": signatures(model, runtime_state(model, trainer))}
        write_json(session / "result.json", result, exclusive=True)
        write_json(session / "status.json", result)
        callback.on_training_end()
        return 0 if complete else 20
    finally:
        telemetry.close()
        if vec is not None:
            vec.close()

"""One learner process. Production always resumes an existing run."""
import argparse
import csv
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from campaign_io import (PROJECT, ROOT, append_json, inside, learner_lock, now, read_json, require,
                         sha, stop_tokens, write_json)
from checkpoint import counters, load, save, validate_saved, verify_source
from identity import check_ready, fingerprint
from plan import DEV_MAPS, INTERVAL, PROFILES, SOURCE_STEP, STRIDE, TARGET_STEP, WIDE_CNN2, require_venv, validate_manifest

ROLLOUT_FIELDS = ("observations", "actions", "rewards", "episode_starts", "returns", "advantages", "values", "log_probs")


def import_training_stack(cfg):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(WIDE_CNN2))
    from wide_cnn2 import make_wide_cnn2_env
    from environment import make_env
    import torch
    import numpy as np
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(cfg.get("learner_torch_threads", 2))
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.cuda.reset_peak_memory_stats()
    factory = make_wide_cnn2_env if cfg["variant"] == "wide_cnn2_fixed_padding" else lambda: make_env(cfg["representation"])
    return torch, np, DummyVecEnv, factory


def check_model(model, vec, cfg, job, continuation, np):
    from gymnasium.spaces import Discrete
    from policies import DenseCNN, PCGRLCNNPolicy, WideCNN, policy_metadata
    from stable_baselines3.common.utils import ConstantSchedule, FloatSchedule
    from stable_baselines3.common.vec_env import DummyVecEnv
    from wide_cnn2 import FixedWidePadding, WideCnn2Network, WideCnn2Policy
    import torch

    profile = job["profile"]
    rep, variant, shape, actions, total, active = PROFILES[profile]
    policy = model.policy
    cls = WideCnn2Policy if profile == "wide_cnn2" else PCGRLCNNPolicy
    net = {"wide_cnn2": WideCnn2Network, "wide_fullyconv2": WideCNN}.get(profile, DenseCNN)
    require(type(policy) is cls and type(policy.network) is net and model.seed == cfg["seed"]
            and policy.representation == rep and policy.cnn_variant == variant and not policy.normalize_images,
            f"Loaded policy architecture does not match {profile}")
    require(type(vec) is DummyVecEnv and vec.num_envs == model.n_envs == cfg["n_envs"] == 50
            and model.device.type == "cuda" and policy.observation_space.shape == shape
            and isinstance(policy.action_space, Discrete) and policy.action_space.n == actions,
            f"Unexpected spaces or device for {profile}")
    obs = model._last_obs
    require(obs.shape == (50, *shape) and obs.dtype == np.float32 and
            np.array_equal(obs, vec.buf_obs[None]) and model._last_episode_starts.shape == (50,),
            "Saved last observation differs from restored vector buffer")
    for rank, env in enumerate(vec.envs):
        core = env.unwrapped
        require(core.representation == rep and (core._max_changes, core._max_iterations) == (39, 7644)
                and core._prob._target_path == 20 and core._prob._rewards == {"regions": 5, "path-length": 1}
                and core._prob._random_probs, f"Unexpected Binary semantics in environment {rank}")
        if profile == "wide_cnn2":
            raw = core._rep._map
            expected = np.pad(raw, ((7, 7), (7, 7)), constant_values=1)
            require(type(env) is FixedWidePadding and np.array_equal(obs[rank, 0], expected), "Saved Wide–Cnn2 padding differs")
        if rep == "wide":
            action_layer = env.env.env if profile == "wide_cnn2" else env.env
            require(action_layer.reverse_action([13, 13, 1]) == 391 and
                    np.array_equal(action_layer.action(30), [1, 1, 0]), "Wide action mapping differs")
    metadata = policy_metadata(policy)
    require(metadata["parameters_total"] == total and metadata["parameters_used_by_ppo"] == active,
            f"Unexpected parameter counts in {profile}")
    for key, value in cfg["ppo"].items():
        if key not in ("clip_range", "clip_range_vf"):
            require(getattr(model, key) == value, f"Loaded PPO hyperparameter differs: {key}")
    schedules = {"learning_rate": model.lr_schedule, "clip_range": model.clip_range, "clip_range_vf": model.clip_range_vf}
    progress_values = (0, .5 - STRIDE / TARGET_STEP, .5, 1)
    recorded = {}
    for name, schedule in schedules.items():
        values = [schedule(p) for p in progress_values]
        require(type(schedule) is FloatSchedule and type(schedule.value_schedule) is ConstantSchedule
                and values == [cfg["ppo"][name]] * len(progress_values),
                f"Nonconstant schedule requires a separate extension decision: {name}")
        recorded[name] = {"class": type(schedule.value_schedule).__name__, "values": values}
    optimizer = policy.optimizer
    adam = job["source"]["adam"]
    require(type(optimizer) is torch.optim.Adam and all(
        group["lr"] == cfg["ppo"]["learning_rate"] and group["eps"] == adam["eps"]
        and list(group["betas"]) == adam["betas"] and group["weight_decay"] == adam["weight_decay"]
        for group in optimizer.param_groups), "Loaded optimizer settings differ")
    require(sum(parameter.numel() for parameter in optimizer.state) == active, "Adam moments missing for active parameters")
    require(len(continuation["trainer"]["episode_returns"]) == len(continuation["trainer"]["episode_lengths"]) == vec.num_envs
            and SOURCE_STEP in continuation["trainer"]["reviews_done"],
            "Unexpected episode accounting or development review state")
    return metadata, {"progress_evaluated": progress_values, **recorded}


def episode_callback(session, trainer, np):
    from stable_baselines3.common.callbacks import BaseCallback
    from pcgrl_runtime_io import guard

    class EpisodeStream(BaseCallback):
        def _on_step(self):
            trainer["episode_returns"] += self.locals["rewards"]
            trainer["episode_lengths"] += 1
            for rank in np.flatnonzero(self.locals["dones"]):
                info = self.locals["infos"][rank] | {"terminal_observation": None}
                append_json(session / "episodes.jsonl", {"timesteps": self.num_timesteps, "env": int(rank), "info": info,
                    "reward": float(trainer["episode_returns"][rank]), "steps": int(trainer["episode_lengths"][rank])})
                trainer["episode_returns"][rank] = 0
                trainer["episode_lengths"][rank] = 0
            if self.n_calls % 32 == 0:
                guard()
            return True

    return EpisodeStream()


def update(model, callback, trainer, torch, np):
    from pcgrl_checkpoint import digest, optimizer_steps
    from pcgrl_runtime_io import guard

    guard()
    torch.cuda.synchronize()
    start = time.perf_counter()
    require(model.collect_rollouts(model.env, callback, model.rollout_buffer, n_rollout_steps=model.n_steps),
            "SB3 rollout ended before a full PPO update")
    torch.cuda.synchronize()
    rollout_seconds = time.perf_counter() - start
    rollout = {name: getattr(model.rollout_buffer, name) for name in ROLLOUT_FIELDS}
    require(all(np.isfinite(data).all() for data in rollout.values()), "Nonfinite rollout data")
    rollout_hash = digest(rollout)
    model._update_current_progress_remaining(model.num_timesteps, TARGET_STEP)
    before = optimizer_steps(model)
    start = time.perf_counter()
    model.train()
    torch.cuda.synchronize()
    update_seconds = time.perf_counter() - start
    after = optimizer_steps(model)
    require(after - before == 16, "Unexpected Adam update count")
    require(all(torch.isfinite(p).all() and (p.grad is None or torch.isfinite(p.grad).all())
                for p in model.policy.parameters()), "Nonfinite policy weights or gradient")
    trainer["rounds"] += 1
    values = {key: float(value) for key, value in model.logger.name_to_value.items()
              if key.startswith("train/") and np.isscalar(value)}
    require(all(math.isfinite(value) for value in values.values()), "Nonfinite PPO statistics")
    return {"round": trainer["rounds"], "timesteps": model.num_timesteps, "epochs": model._n_updates,
            "optimizer_steps": after, "progress_remaining": model._current_progress_remaining,
            "rollout_seconds": rollout_seconds, "update_seconds": update_seconds,
            "training_fps": STRIDE / (rollout_seconds + update_seconds), "rollout_sha256": rollout_hash,
            "cuda_peak_allocated": torch.cuda.max_memory_allocated(), "cuda_peak_reserved": torch.cuda.max_memory_reserved(),
            **values}


def review_terminal(model, run, job, trainer, stopped):
    """Reuse the same development review for all four profiles."""
    from pcgrl_checkpoint import runtime_state, signatures
    from wide_cnn2 import make_wide_cnn2_env
    from environment import make_env
    from development import run_review

    factory = make_wide_cnn2_env if job["profile"] == "wide_cnn2" else lambda: make_env(job["config"]["representation"])
    before = signatures(model, runtime_state(model, trainer))
    done, path = run_review(model, run, job["config"], stopped, factory, DEV_MAPS)
    require(signatures(model, runtime_state(model, trainer)) == before, "Development review modified training state")
    return done, path


def run(campaign, manifest, current, manifest_hash, job, session, input_checkpoint, from_source, restore_only=False):
    cfg = job["config"]
    run_path = campaign / "runs" / job["run_id"]
    request = read_json(session / "session.json")
    acknowledged = set(request["acknowledged_stop_tokens"])
    interrupted = False

    def signal_stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, signal_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal_stop)

    def stopped():
        return interrupted or bool(set(stop_tokens(campaign)) - acknowledged)

    if from_source:
        folder, marker = verify_source(job)
        require(input_checkpoint is None, "Source mode cannot name another checkpoint")
    else:
        folder = inside(input_checkpoint, run_path / "checkpoints")
        marker = read_json(folder / "COMMITTED.json")
        validate_saved(campaign, job, folder, marker, manifest_hash, current)
    start_step = marker["signatures"]["timesteps"]
    require(start_step <= job["end_step"], "Resume checkpoint exceeds this job target")
    started = time.perf_counter()
    torch, np, DummyVecEnv, factory = import_training_stack(cfg)
    from pcgrl_checkpoint import digest, restore_rng, runtime_state, signatures
    from pcgrl_runtime_io import guard, memory, Telemetry
    from stable_baselines3.common.logger import configure
    guard()
    telemetry = Telemetry(session).start()
    vec = None
    try:
        vec = DummyVecEnv([factory for _ in range(cfg["n_envs"])])
        model, state = load(folder, marker, vec, job, from_source)
        policy, schedule = check_model(model, vec, cfg, job, state, np)
        trainer = state["trainer"]
        model.set_logger(configure(str(session / "sb3"), ["csv"]))
        _, callback = model._setup_learn(TARGET_STEP - model.num_timesteps, episode_callback(session, trainer, np),
                                        reset_num_timesteps=False, progress_bar=False)
        callback.on_training_start(locals(), globals())
        require(model.num_timesteps == start_step and model._total_timesteps == TARGET_STEP,
                "Budget/counter changed unexpectedly during SB3 setup")
        restore_rng(state["rng"])
        boundary = signatures(model, runtime_state(model, trainer))
        expected = dict(marker["signatures"])
        if from_source:
            expected["model_runtime"] = digest({**state["model_runtime"], "_total_timesteps": TARGET_STEP})
        require(boundary == expected, f"Restored boundary does not match {folder}")
        init = {"pid": os.getpid(), "utc": now(), "source_checkpoint": str(folder), "from_20m_source": from_source,
                "source_marker_sha256": sha(folder / "COMMITTED.json"), "signatures": boundary, "policy": policy,
                "schedules": schedule, "old_total_timesteps": state["model_runtime"]["_total_timesteps"],
                "new_total_timesteps": TARGET_STEP, "progress_preserved_at_restore": model._current_progress_remaining}
        write_json(session / "initial_state.json", init, new=True)
        if restore_only:
            require(manifest["mode"] == "validation" and model.num_timesteps == job["end_step"],
                    "A restore-only probe must end at its starting step")
            write_json(session / "result.json", {"state": "RESTORED", **init, "added_transitions": 0}, new=True)
            return 0
        initialization_seconds = time.perf_counter() - started
        last_checkpoint = folder
        updates = 0
        timing = dict(rollout_seconds=0.0, optimizer_seconds=0.0, checkpoint_seconds=0.0, development_seconds=0.0)

        def commit(reason):
            t0 = time.perf_counter()
            checkpoint, payload = save(campaign, job, manifest_hash, current, model, trainer, reason)
            seconds = time.perf_counter() - t0
            timing["checkpoint_seconds"] += seconds
            append_json(session / "events.jsonl", {"event": "checkpoint", "utc": now(), "reason": reason,
                        "timesteps": model.num_timesteps, "seconds": seconds, "path": str(checkpoint)})
            return checkpoint, payload

        with (session / "updates.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = None
            while model.num_timesteps < job["end_step"] and not stopped():
                row = update(model, callback, trainer, torch, np)
                updates += 1
                timing["rollout_seconds"] += row["rollout_seconds"]
                timing["optimizer_seconds"] += row["update_seconds"]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                model.logger.dump(model.num_timesteps)
                if model.num_timesteps % INTERVAL == 0:
                    last_checkpoint, _ = commit("periodic_post_update")
                write_json(session / "status.json", {"state": "RUNNING", "pid": os.getpid(),
                    "utc": now(), "timesteps": model.num_timesteps, "last_committed_checkpoint": str(last_checkpoint)})
                print(f"{job['run_id']} update={trainer['rounds']} steps={model.num_timesteps} "
                      f"fps={row['training_fps']:.1f} loss={row['train/loss']:.6f}", flush=True)
        if manifest["mode"] == "production" and model.num_timesteps == TARGET_STEP and not stopped():
            if TARGET_STEP not in trainer["reviews_done"]:
                t0 = time.perf_counter()
                done, path = review_terminal(model, run_path, job, trainer, stopped)
                timing["development_seconds"] = time.perf_counter() - t0
                append_json(session / "events.jsonl", {"event": "development_review", "utc": now(),
                    "timesteps": model.num_timesteps, "complete": done, "folder": path,
                    "seconds": timing["development_seconds"]})
                if done:
                    trainer["reviews_done"].append(TARGET_STEP)
        complete = model.num_timesteps == job["end_step"] and not stopped() and (
            manifest["mode"] == "validation" or TARGET_STEP in trainer["reviews_done"])
        reason = "complete" if complete else "safe_stop"
        checkpoint, payload = commit(reason)
        result = {"state": "COMPLETE" if complete else "STOPPED", "reason": reason, "pid": os.getpid(),
                  "utc": now(), "start_step": start_step, "timesteps": model.num_timesteps,
                  "rounds": trainer["rounds"], "updates_in_session": updates,
                  "added_transitions": model.num_timesteps - start_step, "checkpoint": str(checkpoint),
                  "signatures": payload["signatures"], "init_seconds": initialization_seconds,
                  "wall_seconds": time.perf_counter() - started, **timing,
                  "telemetry": telemetry.summary(), "process_memory": memory(os.getpid()),
                  "cuda_peak_allocated": torch.cuda.max_memory_allocated(), "cuda_peak_reserved": torch.cuda.max_memory_reserved()}
        require(all(result["signatures"][name] == value for name, value in counters(model.num_timesteps).items()),
                "Final counters differ from update boundary")
        write_json(session / "result.json", result, new=True)
        write_json(session / "status.json", result)
        callback.on_training_end()
        return 0 if complete else 20
    finally:
        telemetry.close()
        if vec is not None:
            vec.close()


def main():
    require_venv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--session", type=Path, required=True)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--from-source", action="store_true")
    origin.add_argument("--checkpoint", type=Path)
    parser.add_argument("--restore-only", action="store_true")
    args = parser.parse_args()
    campaign, manifest = validate_manifest(args.campaign)
    job = next(job for job in manifest["jobs"] if job["run_id"] == args.run_id)
    session = inside(args.session, campaign / "runs" / job["run_id"] / "sessions")
    require(read_json(session / "session.json")["run_id"] == job["run_id"], "Session belongs to another run")
    try:
        with learner_lock({"campaign": str(campaign), "run_id": job["run_id"], "session": str(session)}):
            current = fingerprint(manifest)
            check_ready(campaign, manifest, current)
            return run(campaign, manifest, current, sha(campaign / "manifest.json"), job, session,
                       args.checkpoint, args.from_source, args.restore_only)
    except Exception as error:
        failure = {"state": "FAILED", "pid": os.getpid(), "utc": now(), "error": repr(error),
                   "traceback": traceback.format_exc()}
        write_json(session / "error.json", failure, new=True)
        write_json(session / "status.json", failure)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

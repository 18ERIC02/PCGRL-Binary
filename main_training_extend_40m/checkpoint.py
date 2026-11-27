"""Verify, restore and atomically publish complete PPO checkpoints."""
import os
from pathlib import Path

from campaign_io import PROJECT, hash_json, inside, now, read_json, require, retry_windows_lock, sha, unique, write_json
from plan import SOURCE_STEP, STRIDE, TARGET_STEP, SIG_KEYS, check_sha, verify_marker_files


def counters(step):
    return {"timesteps": step, "epochs": step // STRIDE * 4, "optimizer_steps": step // STRIDE * 16}


def verify_source(job):
    source = job["source"]
    folder = inside(PROJECT / source["checkpoint"], PROJECT / source["run"] / "checkpoints")
    check_sha(folder / "COMMITTED.json", source["marker_sha256"])
    marker = read_json(folder / "COMMITTED.json")
    require(marker["reason"] == "complete" and marker["signatures"] == source["weights_and_runtime_signatures"]
            and marker["config_hash"] == source["source_config_hash"] == hash_json(source["source_config"])
            and marker["fingerprint"] == source["source_fingerprint"]
            and marker["files"] == {"model.zip": source["model_sha256"], "runtime.pkl": source["runtime_sha256"]},
            f"Source checkpoint metadata differs: {folder}")
    verify_marker_files(folder, marker)
    return folder, marker


def validate_saved(campaign, job, folder, marker, manifest_hash, fingerprint):
    run = campaign / "runs" / job["run_id"]
    folder = inside(folder, run / "checkpoints")
    require(folder.parent == run / "checkpoints", f"Unexpected checkpoint path: {folder}")
    sig = marker["signatures"]
    step = sig["timesteps"]
    require(marker["schema"] == 1 and marker["run_id"] == job["run_id"]
            and marker["config_hash"] == hash_json(job["config"]) and manifest_hash == marker["manifest_sha256"]
            and fingerprint == marker["fingerprint"]
            and marker["source_marker_sha256"] == job["source"]["marker_sha256"]
            and set(sig) == SIG_KEYS and SOURCE_STEP <= step <= job["end_step"]
            and step % STRIDE == 0 and all(sig[name] == expected for name, expected in counters(step).items()),
            f"Checkpoint provenance or counters differ: {folder}")
    reason = marker["reason"]
    require(reason in ("periodic_post_update", "safe_stop", "complete") and
            (reason != "complete" or step == job["end_step"]), f"Invalid checkpoint reason: {folder}")
    verify_marker_files(folder, marker)


def latest_saved(campaign, job):
    """Only a readable marker in the final directory means the save was published."""
    checkpoints = campaign / "runs" / job["run_id"] / "checkpoints"
    candidates, ignored = [], []
    for folder in checkpoints.iterdir():
        if not folder.is_dir() or folder.name.startswith(".pending_"):
            ignored.append(folder.name)
            continue
        try:
            marker = read_json(folder / "COMMITTED.json")
        except (FileNotFoundError, ValueError):
            ignored.append(folder.name)
            continue
        require(marker.get("schema") == 1 and marker.get("run_id") == job["run_id"], f"Foreign committed marker: {folder}")
        step = marker["signatures"]["timesteps"]
        require(type(step) is int, f"Invalid committed step: {folder}")
        candidates.append((step, marker["reason"] == "complete", marker["created_utc"], folder.name, marker))
    if not candidates:
        return None, None, sorted(ignored)
    _, _, _, name, marker = max(candidates)
    return checkpoints / name, marker, sorted(ignored)


def save(campaign, job, manifest_hash, fingerprint, model, trainer, reason):
    import pickle
    from pcgrl_checkpoint import restore_rng, runtime_state, signatures

    parent = campaign / "runs" / job["run_id"] / "checkpoints"
    name = f"step_{model.num_timesteps:010d}_{unique()}"
    pending, committed = parent / f".pending_{name}", parent / name
    state = runtime_state(model, trainer)
    pending.mkdir()
    try:
        model.save(pending / "model.zip")
        with (pending / "model.zip").open("r+b") as stream:
            os.fsync(stream.fileno())
        with (pending / "runtime.pkl").open("xb") as stream:
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        marker = {"schema": 1, "run_id": job["run_id"], "reason": reason, "created_utc": now(),
                  "config_hash": hash_json(job["config"]), "manifest_sha256": manifest_hash,
                  "source_marker_sha256": job["source"]["marker_sha256"], "fingerprint": fingerprint,
                  "signatures": signatures(model, state),
                  "files": {file: sha(pending / file) for file in ("model.zip", "runtime.pkl")}}
        write_json(pending / "COMMITTED.json", marker, new=True)
        retry_windows_lock(lambda: os.rename(pending, committed))
    finally:
        restore_rng(state["rng"])
    return committed, marker


def load(folder, marker, vec, job, initial_source):
    """Call only after checking both payload hashes of a trusted local checkpoint."""
    import pickle
    from stable_baselines3 import PPO
    from pcgrl_checkpoint import RUNTIME_KEYS, signatures

    with (folder / "runtime.pkl").open("rb") as stream:
        state = pickle.load(stream)
    require(set(state) == {"model_runtime", "rng", "trainer", "vec"} and
            set(state["model_runtime"]) == set(RUNTIME_KEYS), f"Incomplete resume state: {folder}")
    require(state["model_runtime"]["_total_timesteps"] == (SOURCE_STEP if initial_source else TARGET_STEP)
            and state["model_runtime"]["_last_obs"] is not None, f"Invalid saved runtime state: {folder}")
    require(state["trainer"]["rounds"] * STRIDE == marker["signatures"]["timesteps"] and
            set(state["trainer"]) == {"rounds", "episode_returns", "episode_lengths", "reviews_done"},
            f"Missing or inconsistent trainer state: {folder}")
    model = PPO.load(folder / "model.zip", env=vec, device=job["config"]["device"], force_reset=False)
    # This is the proven restore of the existing state graph. No reset() call.
    vec.close()
    vec.__dict__.clear()
    vec.__dict__.update(state["vec"])
    model.observation_space = model.policy.observation_space = vec.observation_space
    model.action_space = model.policy.action_space = vec.action_space
    for key, value in state["model_runtime"].items():
        setattr(model, key, value)
    require(signatures(model, state) == marker["signatures"], f"Restored state differs from checkpoint: {folder}")
    return model, state

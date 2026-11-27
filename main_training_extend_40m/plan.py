"""Inventory finished training runs and bind all future work to their provenance."""
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

from campaign_io import PROJECT, PYTHON, ROOT, hash_json, inside, now, read_json, require, sha, unique, write_json

SOURCE_STEP = 20_480_000
TARGET_STEP = 40_960_000
STRIDE = 6_400
INTERVAL = 256_000
SEEDS = (42, 1042, 2042)
PROFILES = {
    "narrow_cnn2": ("narrow", "snapshot", (1, 28, 28), 3, 584135, 582596),
    "turtle_cnn2": ("turtle", "snapshot", (1, 28, 28), 6, 587213, 584135),
    "wide_fullyconv2": ("wide", "snapshot", (1, 14, 14), 392, 247171, 247171),
    "wide_cnn2": ("wide", "wide_cnn2_fixed_padding", (1, 28, 28), 392, 782153, 782153),
}
LEGACY = PROJECT / "main_training_extend_20m"
WIDE_CNN2 = PROJECT / "main_training_wide_cnn2"
REPRODUCTION = PROJECT / "reproduction_binary"
PRODUCTION = ROOT / "campaigns/binary_40m_continuation"
PROTOCOL = REPRODUCTION / "protocol_lock/locked_protocol.json"
DEV_MAPS = REPRODUCTION / "inputs/initial_maps.npz"
WEIGHT_KEYS = {"model.zip", "runtime.pkl"}
SIG_KEYS = {"weights", "optimizer", "rng", "environment", "model_runtime", "trainer",
            "timesteps", "epochs", "optimizer_steps"}
LIBRARIES = ("torch", "numpy", "gymnasium", "stable-baselines3")


def relative(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def library_identity():
    return {"python": platform.python_version(), "versions": {name: importlib.metadata.version(name) for name in LIBRARIES}}


def require_venv():
    require(Path(sys.executable).resolve() == PYTHON.resolve(), f"Use training interpreter {PYTHON}")


def check_sha(path, expected):
    actual = sha(path)
    require(actual == expected, f"SHA-256 mismatch for {path}: expected {expected}, found {actual}")
    return actual


def source_run(profile, seed):
    rep = PROFILES[profile][0]
    campaign = (WIDE_CNN2 / "campaigns/wide_cnn2_20m" if profile == "wide_cnn2" else
                LEGACY / "campaigns/binary_20m_continuation")
    return campaign / f"{rep}_seed_{seed}"


def verify_marker_files(folder, marker):
    require(set(marker["files"]) == WEIGHT_KEYS, f"Checkpoint payload is incomplete: {folder}")
    for name in sorted(WEIGHT_KEYS):
        check_sha(inside(folder / name, folder), marker["files"][name])


def read_model_metadata(folder):
    with ZipFile(folder / "model.zip") as model:
        return json.loads(model.read("data"))


def checkpoint_source(profile, seed, evidence, identities):
    run = source_run(profile, seed)
    run_path = run / "run.json"
    record = read_json(run_path)
    cfg = record["config"]
    campaign_path = run.parent / "campaign.json"
    campaign = read_json(campaign_path)
    require(str(run) in campaign["runs"] and Path(record["campaign"]).resolve() == run.parent
            and record["validation"] is False, f"Run is not in original production campaign: {run}")
    rep, variant, shape, actions, _, active = PROFILES[profile]
    require((cfg["representation"], cfg["seed"], cfg["variant"], cfg["budget"]) == (rep, seed, variant, SOURCE_STEP),
            f"Wrong training configuration at {run_path}")
    require(cfg["n_envs"] == 50 and cfg["device"] == "cuda" and cfg["runtime"] == "DummyVecEnv",
            f"Unsupported training runtime: {run_path}")
    require(cfg["checkpoint_interval"] == INTERVAL, f"Unexpected checkpoint interval: {run}")
    if profile == "wide_cnn2":
        require(cfg["policy"] == "wide_cnn2.WideCnn2Policy" and cfg["wall_padding"] == 7
                and cfg["observation_shape"] == list(shape) and cfg["n_actions"] == actions
                and cfg["active_parameters"] == active, f"Wide–Cnn2 config mismatch: {run}")
        check_sha(WIDE_CNN2 / "BASELINE.json", cfg["baseline_manifest_sha256"])
    else:
        require(cfg["policy"] == "PCGRLCNNPolicy" and cfg["base_protocol_sha256"] == sha(PROTOCOL),
                f"Original policy/protocol mismatch: {run}")

    completed = []
    for path in (run / "sessions").glob("*/result.json"):
        result = read_json(path)
        if result.get("state") == "COMPLETE" and result.get("reason") == "complete" and result.get("timesteps") == SOURCE_STEP:
            completed.append((path, result))
    require(len(completed) == 1, f"Expected exactly one terminal session at {SOURCE_STEP}: {run}")
    result_path, result = completed[0]
    folder = inside(result["checkpoint"], run / "checkpoints")
    require(folder.parent == run / "checkpoints", f"Unexpected terminal folder: {folder}")
    marker_path = folder / "COMMITTED.json"
    marker = read_json(marker_path)
    sig = marker["signatures"]
    require(marker["schema"] == 1 and marker["reason"] == "complete" and sig == result["signatures"]
            and set(sig) == SIG_KEYS and sig["timesteps"] == SOURCE_STEP and sig["epochs"] == 12_800
            and sig["optimizer_steps"] == 51_200 and result["rounds"] == 3_200
            and marker["config_hash"] == hash_json(cfg), f"Inconsistent terminal state: {folder}")
    verify_marker_files(folder, marker)
    identity = identities[profile, seed]
    require(Path(identity["path"]).resolve() == folder and identity["model_sha"] == marker["files"]["model.zip"]
            and identity["marker_sha"] == sha(marker_path), f"Terminal checkpoint differs from audited evaluation: {folder}")
    fingerprint = marker["fingerprint"]
    require({key: fingerprint[key] for key in ("python", "versions")} == library_identity(),
            f"Python/library version mismatch: {folder}")
    for name, expected in fingerprint["files"].items():
        path = inside(PROJECT / name, PROJECT)
        evidence[relative(path)] = check_sha(path, expected)
    for path in (campaign_path, run_path, result_path, marker_path):
        evidence[relative(path)] = sha(path)
    supervisor = result_path.parent / "supervisor.json"
    if supervisor.exists():
        require(read_json(supervisor)["exit_code"] == 0, f"Recorded source process failed: {supervisor}")
        evidence[relative(supervisor)] = sha(supervisor)
    data = read_model_metadata(folder)
    require((data["num_timesteps"], data["_total_timesteps"], data["_n_updates"], data["seed"], data["n_envs"])
            == (SOURCE_STEP, SOURCE_STEP, 12800, seed, cfg["n_envs"]),
            f"Wrong model metadata: {folder}")
    require(data["_current_progress_remaining"] == 0.0, f"Unexpected terminal progress: {folder}")
    for name, value in cfg["ppo"].items():
        if name in ("clip_range", "clip_range_vf"):
            require(data[name]["value_schedule"] == f"ConstantSchedule(val={value})",
                    f"Schedule for {name} depends on progress or is unknown: {folder}")
        else:
            require(data[name] == value, f"Model PPO hyperparameter mismatch: {folder}/{name}")
    kwargs = data["policy_kwargs"]
    require(kwargs.get("representation", "wide") == rep and kwargs.get("cnn_variant", variant) == variant,
            f"Wrong policy kwargs: {folder}")
    adam = kwargs["optimizer_kwargs"]
    require(adam == {"eps": 1e-5, "betas": [0.9, 0.999], "weight_decay": 0}
            and cfg.get("adam", adam) == adam and "torch.optim.adam.Adam" in str(kwargs["optimizer_class"]),
            f"Adam metadata mismatch: {folder}")
    return {"run": relative(run), "checkpoint": relative(folder), "marker_sha256": sha(marker_path),
            "model_sha256": marker["files"]["model.zip"], "runtime_sha256": marker["files"]["runtime.pkl"],
            "weights_and_runtime_signatures": sig, "terminal_result": relative(result_path),
            "source_config": cfg, "source_config_hash": marker["config_hash"], "source_fingerprint": fingerprint,
            "adam": adam, "supervisor_exit_code": 0 if supervisor.exists() else None}


def evaluation_checkpoint_identities():
    old = read_json(PROJECT / "evaluation_10m_20m_v1/manifest.json")
    new = read_json(PROJECT / "evaluation_wide_cnn2_20261114_180232/manifest.json")
    reps = {"narrow": "narrow_cnn2", "turtle": "turtle_cnn2", "wide": "wide_fullyconv2"}
    keys = {(reps[item["rep"]], item["seed"]): item for item in old["checkpoints"] if item["step"] == SOURCE_STEP}
    keys.update({("wide_cnn2", item["seed"]): item for item in new["new_checkpoints"] if item["step"] == SOURCE_STEP})
    require(len(keys) == 12, "Missing evaluated terminal checkpoint identities")
    return keys


def target_config(original):
    return {**original, "budget": TARGET_STEP, "review_steps": [*original["review_steps"], TARGET_STEP],
            **({"fresh_initialization": False} if "fresh_initialization" in original else {}),
            **({"runtime_budget_delta": "Resume 20.48M to 40.96M, unchanged PPO and environment"}
               if "runtime_budget_delta" in original else {})}


def write_campaign(campaign, metadata, jobs):
    campaign = inside(campaign, ROOT)
    campaign.mkdir(parents=True)
    for name in ("runs", "control", "supervisors"):
        (campaign / name).mkdir()
    for job in jobs:
        run = campaign / "runs" / job["run_id"]
        for name in ("sessions", "checkpoints", "development_reviews"):
            (run / name).mkdir(parents=True)
        write_json(run / "run.json", job, new=True)
    write_json(campaign / "manifest.json", {**metadata, "jobs": jobs}, new=True)


def prepare():
    require_venv()
    evidence = {}
    source_manifest_files = (PROTOCOL, DEV_MAPS, LEGACY / "inputs/development_maps.npz",
                             PROJECT / "evaluation_10m_20m_v1/manifest.json",
                             PROJECT / "evaluation_wide_cnn2_20261114_180232/manifest.json")
    for path in source_manifest_files:
        evidence[relative(path)] = sha(path)
    require(sha(DEV_MAPS) == sha(LEGACY / "inputs/development_maps.npz"), "Development map bytes differ between sources")
    jobs, failures = [], []
    identities = evaluation_checkpoint_identities()
    for profile in PROFILES:
        for seed in SEEDS:
            run_id = f"{profile}_seed_{seed}"
            try:
                source = checkpoint_source(profile, seed, evidence, identities)
                jobs.append({"run_id": run_id, "profile": profile, "seed": seed, "end_step": TARGET_STEP,
                             "config": target_config(source["source_config"]), "source": source})
            except Exception as error:
                failures.append({"run_id": run_id, "error": repr(error)})
    if failures:
        write_json(ROOT / f"SOURCE_INVENTORY_FAIL_{unique()}.json", {"status": "FAIL", "failures": failures}, new=True)
        raise RuntimeError(f"Source checkpoint inventory blocked: {failures}")
    write_campaign(PRODUCTION, {"schema": 1, "mode": "production", "created_utc": now(),
        "starting_step": SOURCE_STEP, "target_step": TARGET_STEP, "added_per_run": TARGET_STEP - SOURCE_STEP,
        "total_added_transitions": (TARGET_STEP - SOURCE_STEP) * len(jobs),
        "selection": "Unique matching COMPLETE session, COMMITTED.json, and evaluated model identity",
        "extension_decided_after_viewing_20m_evaluation": True,
        "final_test_pool_loaded": False, "source_sha256": evidence, **library_identity()}, jobs)
    print(f"Verified immutable sources for {len(jobs)} jobs, {PRODUCTION / 'manifest.json'}")


def validate_manifest(campaign):
    campaign = inside(campaign, ROOT)
    manifest = read_json(campaign / "manifest.json")
    require(manifest["schema"] == 1 and manifest["starting_step"] == SOURCE_STEP
            and manifest["target_step"] == TARGET_STEP, "Unexpected campaign schema or budget")
    jobs = manifest["jobs"]
    if manifest["mode"] == "production":
        require(campaign == PRODUCTION and [job["run_id"] for job in jobs]
                == [f"{profile}_seed_{seed}" for profile in PROFILES for seed in SEEDS],
                "Invalid production run order or identity")
        require(all(job["end_step"] == TARGET_STEP for job in jobs), "Production target must be 40.96M")
    else:
        require(manifest["mode"] == "validation" and campaign.is_relative_to(ROOT / "validation"),
                "Validation manifest must be in the validation tree")
        require(jobs and all(SOURCE_STEP <= job["end_step"] <= SOURCE_STEP + 4 * STRIDE for job in jobs),
                "Validation must stay within four PPO updates of source")
    require(len({job["run_id"] for job in jobs}) == len(jobs), "Duplicate run ID")
    for job in jobs:
        run = campaign / "runs" / job["run_id"]
        require(job["run_id"] == f"{job['profile']}_seed_{job['seed']}" and job["seed"] in SEEDS
                and job["config"] == target_config(job["source"]["source_config"])
                and read_json(run / "run.json") == job and (job["end_step"] - SOURCE_STEP) % STRIDE == 0,
                f"Invalid job config or path: {run}")
    return campaign, manifest


if __name__ == "__main__":
    prepare()

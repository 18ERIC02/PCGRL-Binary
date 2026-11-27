"""Campaign config and source fingerprint shared by validation and production."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from pcgrl_runtime_io import ROOT, WORK, contained, now, read_json, sha, write_json

SEEDS = (42, 1042, 2042)
BUDGET = 20_480_000
CHECKPOINT_INTERVAL = 256_000
REVIEW_STEPS = (1_024_000, 10_240_000, BUDGET)
CAMPAIGN = ROOT / "campaigns/wide_cnn2_20m"


def config(seed):
    if seed not in SEEDS:
        raise ValueError(f"Unsupported seed {seed}")
    baseline = read_json(ROOT / "BASELINE.json")
    return {
        "schema": 1, "representation": "wide", "seed": seed, "policy": "wide_cnn2.WideCnn2Policy",
        "variant": "wide_cnn2_fixed_padding", "observation_shape": [1, 28, 28], "wall_padding": 7,
        "n_actions": 392, "active_parameters": 782153, "budget": BUDGET, "checkpoint_interval": CHECKPOINT_INTERVAL,
        "review_steps": list(REVIEW_STEPS), "learner_torch_threads": baseline["learner_torch_threads"],
        "runtime": baseline["runtime"], "device": baseline["device"], "n_envs": baseline["n_envs"],
        "ppo": baseline["ppo"], "adam": baseline["adam"], "fresh_initialization": True,
        "baseline_manifest_sha256": sha(ROOT / "BASELINE.json"),
    }


def logical_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def fingerprint():
    source = WORK / "reproduction_binary"
    paths = [source / "environment.py", source / "policies.py", *sorted((source / "ported").glob("*.py"))]
    paths.extend(WORK / p for p in ("hardware_benchmark/resources.py", "reproduction_binary/inputs/initial_maps.npz",
                                    "reproduction_binary/protocol_lock/locked_protocol.json"))
    paths.extend(ROOT / name for name in ("BASELINE.json", "pcgrl_runtime_io.py", "pcgrl_config.py",
                  "pcgrl_checkpoint.py", "pcgrl_development.py", "train_run.py", "wide_cnn2.py", "pcgrl_engine.py"))
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "gymnasium", "stable-baselines3")}
    if versions != read_json(ROOT / "BASELINE.json")["versions"]:
        raise RuntimeError("Training library versions differ from completed Wide baseline")
    return {"files": {str(path.relative_to(WORK)): sha(path) for path in paths},
            "python": platform.python_version(), "versions": versions}


def create_run(path, seed, campaign, validation=False):
    folder = contained(path, ROOT)
    folder.mkdir(parents=True)
    for name in ("checkpoints", "sessions", "control", "development_reviews"):
        (folder / name).mkdir()
    write_json(folder / "run.json", {"created_utc": now(), "campaign": str(Path(campaign).resolve()),
               "validation": validation, "config": config(seed)}, exclusive=True)
    return folder


def validate_run(path):
    folder = contained(path, ROOT)
    record = read_json(folder / "run.json")
    campaign = contained(record["campaign"], ROOT)
    if folder.parent != campaign or record["config"] != config(record["config"]["seed"]):
        raise RuntimeError("Run configuration or campaign path differs")
    if not record["validation"] and (campaign != CAMPAIGN or folder.name != f"wide_seed_{record['config']['seed']}"):
        raise RuntimeError("Unexpected production run path")
    return folder, record


def scheduled_checkpoint(step):
    return step > 0 and step % CHECKPOINT_INTERVAL == 0

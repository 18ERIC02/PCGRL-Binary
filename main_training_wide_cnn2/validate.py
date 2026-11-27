"""Test environment equivalence, actual CUDA workload, and cross-process resume."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

from launcher import launch, latest_checkpoint, resources, PYTHON, SUPERVISOR_LOCK
from pcgrl_config import BUDGET, CHECKPOINT_INTERVAL, create_run, fingerprint
from pcgrl_runtime_io import GIB, ROOT, WORK, TrainingLock, read_json, sha, unique, write_json

MIB = 1024 ** 2


def technical():
    import numpy as np
    import torch
    from stable_baselines3.common.env_checker import check_env

    from pcgrl_config import config
    from wide_cnn2 import FixedWidePadding, WideCnn2Policy, make_env, make_wide_cnn2_env
    from policies import DenseCNN, flatten_nhwc, policy_metadata

    def match_observation(raw, padded):
        assert padded.shape == (1, 28, 28) and padded.dtype == np.float32
        np.testing.assert_array_equal(raw, padded[:, 7:21, 7:21])
        mask = np.ones((28, 28), dtype=bool)
        mask[7:21, 7:21] = False
        assert np.all(padded[:, mask] == 1)

    baseline, modified = make_env("wide"), make_wide_cnn2_env()
    try:
        check_env(modified, warn=True)
        from environment import JointWideAction
        action_wrapper = modified.env.env
        assert isinstance(action_wrapper, JointWideAction)
        for index in range(392):
            y, x, tile = np.unravel_index(index, (14, 14, 2))
            action = action_wrapper.action(index)
            np.testing.assert_array_equal(action, [x, y, tile])
            assert action_wrapper.reverse_action(action) == index
        steps = 0
        for seed in (42, 1042, 2042):
            raw, info = baseline.reset(seed=seed)
            padded, other_info = modified.reset(seed=seed)
            assert info == other_info
            match_observation(raw, padded)
            rng = np.random.default_rng(seed + 1)
            for episode in range(4):
                while True:
                    action = int(rng.integers(392))
                    raw, *transition = baseline.step(action)
                    padded, *other_transition = modified.step(action)
                    assert transition == other_transition
                    match_observation(raw, padded)
                    steps += 1
                    if transition[1] or transition[2]:
                        break
                raw, info = baseline.reset()
                padded, other_info = modified.reset()
                assert info == other_info
                match_observation(raw, padded)

        torch.set_num_threads(2)
        torch.manual_seed(42)
        reference = DenseCNN(392, "snapshot")
        torch.manual_seed(42)
        adam = config(42)["adam"]
        policy = WideCnn2Policy(modified.observation_space, modified.action_space, lambda _: .00025,
                               optimizer_class=torch.optim.Adam,
                               optimizer_kwargs=dict(adam, betas=tuple(adam["betas"])))
        # Removing the unused Q constructor and changing construction order
        # change RNG consumption. Check the initializer's invariant per layer.
        from math import sqrt
        for name, layer in (*policy.network.convs.items(), ("fc", policy.network.fc),
                            ("pi", policy.network.pi), ("vf", policy.network.vf)):
            expected = reference.convs[name] if name in reference.convs else getattr(reference, name)
            assert layer.weight.shape == expected.weight.shape
            gain = {"pi": .01, "vf": 1.0}.get(name, sqrt(2))
            for candidate in (layer, expected):
                weight = candidate.weight.detach().flatten(1).double()
                basis = weight if weight.shape[0] <= weight.shape[1] else weight.T
                target = torch.eye(len(basis), dtype=weight.dtype) * gain ** 2
                torch.testing.assert_close(basis @ basis.T, target, rtol=2e-5, atol=2e-6)
                assert not torch.count_nonzero(candidate.bias)
        assert not hasattr(policy.network, "q")
        metadata = policy_metadata(policy)
        assert metadata["parameters_total"] == metadata["parameters_used_by_ppo"] == 782153
        policy = policy.to("cuda")
        observations = torch.from_numpy(np.stack([padded] * 3)).to("cuda")
        activations = []
        hooks = [layer.register_forward_hook(lambda _, inputs, result: activations.append(tuple(result.shape)))
                 for layer in policy.network.convs.values()]
        logits, values = policy.network(observations)
        for hook in hooks:
            hook.remove()
        assert activations == [(3, 32, 13, 13), (3, 64, 6, 6), (3, 64, 4, 4)]
        assert logits.shape == (3, 392) and values.shape == (3, 1)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all()
        assert torch.any(logits < 0) and torch.any(logits > 0)
        assert torch.equal(flatten_nhwc(observations), observations.permute(0, 2, 3, 1).reshape(3, -1))
        assert isinstance(modified, FixedWidePadding)
        return {"status": "PASS", "steps_compared": steps, "episodes_compared": 12,
                "action_indices_verified": 392, "cnn2_orthogonal_gains_and_zero_bias_verified": True,
                "conv_shapes": activations, "actor_shape": list(logits.shape), "critic_shape": list(values.shape),
                "policy": metadata}
    finally:
        baseline.close()
        modified.close()


def update_rows(session):
    with (session / "updates.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(continuous, prefix, resumed):
    full, interrupted, final = [read_json(path / "result.json") for path in (continuous, prefix, resumed)]
    restored = read_json(resumed / "initial_state.json")
    fields = ("timesteps", "epochs", "optimizer_steps", "rollout_sha256", "train/loss",
              "train/approx_kl", "train/entropy_loss", "train/policy_gradient_loss", "train/value_loss")
    left = update_rows(continuous)
    right = update_rows(prefix) + update_rows(resumed)
    equal_updates = len(left) == len(right) == 8 and all(
        all(row[field] == other[field] for field in fields) for row, other in zip(left, right))
    result = {"processes": [full["pid"], interrupted["pid"], final["pid"]],
              "restored_boundary_bitwise": interrupted["signatures"] == restored["signatures"],
              "final_state_bitwise": {key: value == final["signatures"][key]
                                      for key, value in full["signatures"].items()},
              "equal_updates": equal_updates, "stop_reason": interrupted["reason"],
              "stop_step": interrupted["timesteps"], "final_step": full["timesteps"],
              "final_optimizer_steps": full["signatures"]["optimizer_steps"]}
    assert len(set(result["processes"])) == 3
    assert result["restored_boundary_bitwise"] and all(result["final_state_bitwise"].values())
    assert equal_updates and result["stop_reason"] == "safe_stop" and result["final_step"] == 51200
    return result


def benchmark(session, starting_resources, extra_sessions):
    rows = update_rows(session)
    result = read_json(session / "result.json")
    seconds = sum(float(row["rollout_seconds"]) + float(row["update_seconds"]) for row in rows)
    fps = result["timesteps"] / seconds
    end_to_end_fps = result["timesteps"] / (result["wall_seconds"] - result["init_seconds"])
    samples = [json.loads(line) for folder in (session, *extra_sessions)
               for line in (folder / "resources.jsonl").read_text(encoding="utf-8").splitlines()]
    results = [read_json(folder / "result.json") for folder in (session, *extra_sessions)]
    ram_min = min(s["system"]["physical_available"] for s in samples)
    commit_min = min(s["system"]["commit_limit"] - s["system"]["commit_total"] for s in samples)
    vram = max(r["cuda_peak_reserved"] for r in results)
    gpu_use = [s["gpu"]["used_mib"] for s in samples if "gpu" in s]
    assert gpu_use
    gpu_free_min = min(s["gpu"]["free_mib"] for s in samples if "gpu" in s) * MIB
    # Add margins to the actual transient resource use, including checkpoint restore.
    minimum = {
        "available_ram": max(2 * GIB, starting_resources["available_ram"] - ram_min + int(1.0 * GIB)),
        "commit_headroom": max(4 * GIB, max(r["process_memory"]["peak_private_commit"] for r in results) + int(2.25 * GIB)),
        "cuda_free": max(vram, starting_resources["cuda_free"] - gpu_free_min) + 512 * MIB,
        "disk_free": 10 * GIB,
    }
    report = {
        "workload": "50 DummyVecEnv, 128 steps/environment, 1600 minibatch, 4 epochs, CUDA",
        "updates": len(rows), "transitions": result["timesteps"], "rollout_and_update_seconds": seconds,
        "fps_rollout_and_update": fps, "fps_excluding_init": end_to_end_fps,
        "hours_per_run": BUDGET / end_to_end_fps / 3600, "hours_three_runs": 3 * BUDGET / end_to_end_fps / 3600,
        "rss_peak_bytes": max(r["process_memory"]["peak_rss"] for r in results),
        "private_commit_peak_bytes": max(r["process_memory"]["peak_private_commit"] for r in results),
        "available_ram_min_bytes": ram_min, "commit_headroom_min_bytes": commit_min,
        "cuda_allocated_peak_bytes": max(r["cuda_peak_allocated"] for r in results),
        "cuda_reserved_peak_bytes": vram, "gpu_total_used_peak_mib": max(gpu_use),
        "gpu_free_min_bytes": gpu_free_min, "starting_resources": starting_resources,
        "continuous_session": str(session),
    }
    return report, minimum


def main():
    folder = ROOT / "validation" / unique()
    (folder / "control").mkdir(parents=True)
    snapshot = fingerprint()
    starting = resources()
    probe_log = folder / "technical.log"
    with probe_log.open("x", encoding="utf-8") as output:
        process = subprocess.run([str(PYTHON), "-B", "-u", str(Path(__file__)), "--technical", str(folder)],
                                 cwd=WORK, stdout=output, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        raise RuntimeError(f"Environment/model validation failed. See {probe_log}")
    continuous_run = create_run(folder / "continuous", 42, folder, validation=True)
    split_run = create_run(folder / "split", 42, folder, validation=True)
    code, continuous = launch(continuous_run, limit=8)
    assert code == 20, continuous
    code, prefix = launch(split_run, limit=3, stop_after_first_update=True)
    assert code == 20, prefix
    checkpoint, marker = latest_checkpoint(split_run)
    assert marker["reason"] == "safe_stop"
    code, resumed = launch(split_run, checkpoint=checkpoint, limit=8 - marker["signatures"]["timesteps"] // 6400)
    assert code == 20, resumed
    comparison = compare(continuous, prefix, resumed)
    write_json(folder / "resume_comparison.json", comparison, exclusive=True)
    for lock_name in (".training.lock", SUPERVISOR_LOCK):
        with TrainingLock(lock_name):
            duplicate = subprocess.run([str(PYTHON), "-B", "-c",
                "from pcgrl_runtime_io import TrainingLock\nimport sys\nwith TrainingLock(sys.argv[1]): pass", lock_name],
                cwd=ROOT, capture_output=True, text=True)
            assert duplicate.returncode != 0 and "TRAINING_LOCK_BUSY" in duplicate.stderr
    assert [t for t in range(6400, BUDGET + 1, 6400) if t % CHECKPOINT_INTERVAL == 0] == list(
        range(256000, BUDGET + 1, 256000))
    # Corrupt a disposable copy, never a real checkpoint.
    fixture = split_run / "checkpoints/checksum_negative_test"
    shutil.copytree(checkpoint, fixture)
    with (fixture / "model.zip").open("ab") as stream:
        stream.write(b"checksum regression probe")
    code, rejected = launch(split_run, checkpoint=fixture, limit=1)
    assert code == 1 and "Checkpoint checksum mismatch" in read_json(rejected / "error.json")["error"]
    assert fingerprint() == snapshot
    baseline = read_json(ROOT / "BASELINE.json")
    for relative, expected in baseline["files_sha256"].items():
        assert sha(WORK / relative) == expected, relative
    report, minimum = benchmark(continuous, starting, (prefix, resumed))
    write_json(folder / "benchmark.json", report, exclusive=True)
    write_json(ROOT / "READINESS.json", {"status": "PASS", "validation": str(folder),
               "fingerprint": snapshot, "launcher_sha256": sha(ROOT / "launcher.py"),
               "preflight_minimum_bytes": minimum, "benchmark": report, "resume": comparison,
               "checkpoint_checksum_rejection": True, "duplicate_learner_and_supervisor_rejected": True,
               "baseline_hashes_unchanged": len(baseline["files_sha256"])}, exclusive=True)
    print(f"PASS {folder}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--technical":
        sys.dont_write_bytecode = True
        write_json(Path(sys.argv[2]) / "technical.json", technical(), exclusive=True)
    else:
        main()

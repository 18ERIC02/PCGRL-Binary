"""Read-only inference with the hash-pinned episode loop from the previous evaluation."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

from provenance import (HERE, PROJECT, SOURCE, WIDE_TRAIN, PROFILE, FINAL, check_sha,
                        legacy, load_pool, preflight_manifest, read_json, require, sha, verify_inputs)

PAYLOAD = {"result.json", "trace.npz", "sampling.npz", "before_after.png"}
CASE_FIELDS = ("seed", "map_id", "budget", "trajectory_seed", "action_seed", "initial_map_sha",
               "max_changes", "max_iterations")


def utc():
    return datetime.now(timezone.utc).isoformat()


def durable(path):
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def publish(src, dest):
    for attempt in range(40):
        try:
            # No replacement of a previously committed episode.
            os.rename(src, dest)
            return
        except PermissionError as error:
            if attempt == 39 or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(.05)


def imports():
    sys.path.insert(0, str(WIDE_TRAIN))
    legacy.imports(SOURCE)


def checked_model(item):
    from pcgrl_checkpoint import digest
    from policies import PCGRLCNNPolicy, DenseCNN, WideCNN
    from wide_cnn2 import WideCnn2Policy, WideCnn2Network

    folder = PROJECT / item["path"]
    check_sha(folder / "model.zip", item["model_sha"])
    check_sha(folder / "COMMITTED.json", item["marker_sha"])
    model = legacy.load_model({**item, "path": folder}, "cpu")
    profile = item["profile"]
    wanted = PROFILE[profile]
    policy = model.policy
    cnn2_wide = profile == "wide_cnn2"
    network = WideCnn2Network if cnn2_wide else WideCNN if profile == "wide_fullyconv2" else DenseCNN
    parameters = legacy.policy_metadata(policy)
    require(type(policy) is (WideCnn2Policy if cnn2_wide else PCGRLCNNPolicy)
            and type(policy.network) is network and model.seed == item["seed"]
            and model._total_timesteps == item["step"] and model._n_updates == item["signatures"]["epochs"]
            and not policy.normalize_images and policy.cnn_variant == wanted["variant"]
            and parameters["observation_shape"] == wanted["shape"] and parameters["action_count"] == wanted["actions"]
            and parameters["parameters_total"] == wanted["total"] and parameters["parameters_used_by_ppo"] == wanted["active"],
            f"Loaded network/spaces differ: {item['path']}")
    optimizer_sha = digest(policy.optimizer.state_dict())
    require(digest(policy.state_dict()) == item["signatures"]["weights"]
            and optimizer_sha == item["signatures"]["optimizer"], f"ZIP weight/Adam state differs: {item['path']}")
    return model, parameters, optimizer_sha


@contextmanager
def environment_for(profile):
    from environment import make_env
    from wide_cnn2 import FixedWidePadding

    def factory(rep, **kwargs):
        require(rep == PROFILE[profile]["rep"], "Wrong representation dispatched")
        env = make_env(rep, **kwargs)
        return FixedWidePadding(env) if profile == "wide_cnn2" else env

    previous = legacy.make_env
    legacy.make_env = factory
    try:
        yield factory
    finally:
        legacy.make_env = previous


class CDFWitness:
    """Delegate to NumPy unchanged and record the winning interval of the old search."""
    def __init__(self, numpy):
        self.numpy = numpy
        self.records = []

    def __getattr__(self, name):
        return getattr(self.numpy, name)

    def searchsorted(self, cdf, uniform, *, side):
        action = self.numpy.searchsorted(cdf, uniform, side=side)
        lower = cdf[action - 1] if action else 0.0
        self.records.append((uniform, lower, cdf[action]))
        return action


class CachedPolicy:
    """Read-only memoization of exact CPU probabilities for identical observations."""
    def __init__(self, model):
        native = model.policy
        shape = model.observation_space.shape
        np = legacy.np

        @lru_cache(maxsize=4096)
        def distribution(observation_bytes):
            observation = np.frombuffer(observation_bytes, dtype=np.float32).reshape(shape).copy()
            tensor, _ = native.obs_to_tensor(observation)
            probs = native.get_distribution(tensor).distribution.probs.detach().clone()
            return SimpleNamespace(distribution=SimpleNamespace(probs=probs))

        self.get_distribution = distribution

    @staticmethod
    def obs_to_tensor(observation):
        # The frozen wrappers produce a C-order CHW float32 observation.
        return observation.tobytes(order="C"), False


def sampled_episode(profile, model, initial, cursor, case):
    witness = CDFWitness(legacy.np)
    numpy = legacy.np
    legacy.np = witness
    try:
        row, trace = legacy.episode(PROFILE[profile]["rep"], model, initial, cursor, case["budget"],
                                    case["trajectory_seed"], case["action_seed"])
    finally:
        legacy.np = numpy
    require(len(witness.records) == row["steps"], "Sampling witness count differs from action count")
    return row, trace, numpy.array(witness.records, dtype=numpy.float64)


def check_observation_and_actions(factory, item, initial, cursor):
    np = legacy.np
    rep, profile = item["rep"], item["profile"]
    env = factory(rep, change_percentage=0.0)
    try:
        options = {"initial_map": initial}
        if rep != "wide":
            options["cursor"] = cursor
        obs, info = env.reset(seed=991131, options=options)
        if profile == "wide_cnn2":
            expected = np.pad(initial, 7, constant_values=1)
        elif rep == "wide":
            expected = initial
        else:
            x, y = cursor
            expected = np.pad(initial, 14, constant_values=1)[y:y+28, x:x+28]
        require(obs.dtype == np.float32 and np.array_equal(obs[0], expected)
                and env.observation_space.contains(obs) and env.action_space.n == PROFILE[profile]["actions"]
                and info["max_changes"] == 1 and info["max_iterations"] == 196, f"Wrong preprocessing or budget: {profile}")
        if rep == "wide":
            actions = env.env.env if profile == "wide_cnn2" else env.env
            for i in range(392):
                y, x, tile = np.unravel_index(i, (14, 14, 2))
                require(np.array_equal(actions.action(i), [x, y, tile])
                        and actions.reverse_action([x, y, tile]) == i, f"Wide action mapping differs: {i}")
        else:
            # Exercise each N/T action from identical map and cursor. A no-op may still move the cursor.
            for action in range(env.action_space.n):
                env.reset(seed=991131, options=options)
                x, y = map(int, cursor)
                expected_map = initial.copy()
                if rep == "narrow" and action:
                    expected_map[y, x] = action - 1
                if rep == "turtle" and action >= 4:
                    expected_map[y, x] = action - 4
                env.step(action)
                core = env.unwrapped
                require(np.array_equal(core._rep._map, expected_map), f"Edit action differs: {rep}/{action}")
                if rep == "turtle":
                    dx, dy = ((-1, 0), (1, 0), (0, -1), (0, 1))[action] if action < 4 else (0, 0)
                    require((core._rep._x, core._rep._y) == (x + dx, y + dy), f"Turtle move differs: {action}")
        return obs
    finally:
        env.close()


def checked_heads(model, profile, obs):
    torch = legacy.torch
    with torch.inference_mode():
        tensor, _ = model.policy.obs_to_tensor(obs)
        network = model.policy.network
        logits, value = network(tensor)
        require(logits.shape == (1, PROFILE[profile]["actions"]) and value.shape == (1, 1)
                and torch.isfinite(logits).all() and torch.isfinite(value).all(), "Invalid policy heads")
        if profile == "wide_fullyconv2":
            expected = network.shared(tensor).permute(0, 2, 3, 1).reshape(1, 392)
        else:
            features = tensor
            for layer, shape in zip(network.convs.values(), ((32, 13, 13), (64, 6, 6), (64, 4, 4))):
                features = torch.relu(layer(features))
                require(features.shape[1:] == shape, f"Wrong convolution size: {profile}")
            hidden = torch.relu(network.fc(features.permute(0, 2, 3, 1).reshape(1, 1024)))
            expected = network.pi(hidden)
            require(torch.equal(value, network.vf(hidden)), f"Wrong critic: {profile}")
        require(torch.equal(logits, expected), f"Unexpected NHWC flatten or logits transformation: {profile}")


def smoke(manifest):
    from pcgrl_checkpoint import digest
    np = legacy.np
    maps = np.random.default_rng(991130).integers(0, 2, (14, 14), dtype=np.uint8)
    cursor = np.array([7, 7])
    results = []
    for item in manifest["new_models"]:
        profile = item["profile"]
        model, policy_metadata, adam_sha = checked_model(item)
        before = legacy.weights_sha(model)
        case = {"budget": .2, "trajectory_seed": 991131, "action_seed": 991132}
        with environment_for(profile) as factory:
            observation = check_observation_and_actions(factory, item, maps, cursor)
            checked_heads(model, profile, observation)
            plain, expected = legacy.episode(item["rep"], model, maps, cursor, .2, 991131, 991132)
            actual, trace, cdf = sampled_episode(profile, SimpleNamespace(policy=CachedPolicy(model)), maps, cursor, case)
        require(all(np.array_equal(trace[k], expected[k]) for k in expected)
                and all(plain[k] == actual[k] for k in plain if k != "wall_seconds"), f"Cached CPU inference differs: {item['path']}")
        u = np.random.default_rng(case["action_seed"]).random(196 * 196)[:len(cdf)]
        require(np.array_equal(cdf[:, 0], u) and ((cdf[:, 1] <= u) & (u < cdf[:, 2])).all()
                and legacy.weights_sha(model) == before and digest(model.policy.optimizer.state_dict()) == adam_sha,
                f"Smoke sampling/weights/Adam mismatch: {item['path']}")
        row = {"status": "PASS", "profile": profile, "seed": item["seed"], "policy": policy_metadata,
               "synthetic_steps": actual["steps"], "uncached_legacy_trajectory_exact": True,
               "preprocessing_and_action_mapping": True, "weights_sha256": before,
               "adam_signature": adam_sha}
        results.append(row)
        print(f"SMOKE PASS {profile} seed={item['seed']}: {actual['steps']} actions", flush=True)
    require(len(results) == 12, "All 12 models must pass smoke")
    return results


def committed(out, job, case, model, manifest_sha):
    folder = out / "episodes" / job["profile"] / job["episode_id"]
    if not folder.exists():
        return None
    marker = read_json(folder / "COMMITTED.json")
    require(marker["manifest_sha256"] == manifest_sha and marker["profile"] == job["profile"]
            and marker["episode_id"] == job["episode_id"] and marker["checkpoint_sha256"] == model["model_sha"]
            and set(marker["files"]) == PAYLOAD and {p.name for p in folder.iterdir()} == PAYLOAD | {"COMMITTED.json"},
            f"Unexpected commit metadata/files: {folder}")
    for name, digest in marker["files"].items():
        check_sha(folder / name, digest)
    row = read_json(folder / "result.json")
    require(all(row[field] == case[field] for field in CASE_FIELDS)
            and row["rep"] == model["rep"] and row["agent"] == f"ppo_{FINAL}" and row["checkpoint_step"] == FINAL
            and row["checkpoint_sha"] == model["model_sha"] and row["episode_id"] == job["episode_id"]
            and row["artifact_sha"] == marker["files"]["trace.npz"], f"Committed episode identity differs: {folder}")
    return folder, marker, row


def commit(out, job, case, item, manifest_sha, row, trace, cdf):
    np = legacy.np
    parent = out / "episodes" / job["profile"]
    stage = out / "pending" / f"{job['profile']}_{job['episode_id']}_{time.time_ns()}"
    stage.mkdir(parents=True)
    np.savez_compressed(stage / "trace.npz", **trace)
    np.savez_compressed(stage / "sampling.npz", uniform=cdf[:, 0], cdf_lower=cdf[:, 1], cdf_upper=cdf[:, 2])
    pair = np.concatenate((trace["initial"], np.ones((14, 1), dtype=np.uint8), trace["final"]), axis=1)
    legacy.Image.fromarray(((1 - pair) * 255).astype(np.uint8)).resize(
        (464, 224), resample=legacy.Image.Resampling.NEAREST).save(stage / "before_after.png")
    for name in PAYLOAD - {"result.json"}:
        durable(stage / name)
    row.update(agent=f"ppo_{FINAL}", rep=item["rep"], seed=case["seed"], map_id=case["map_id"],
               checkpoint_step=FINAL, checkpoint_sha=item["model_sha"], episode_id=job["episode_id"],
               artifact_sha=sha(stage / "trace.npz"))
    legacy.write_json(stage / "result.json", row)
    legacy.write_json(stage / "COMMITTED.json", {"manifest_sha256": manifest_sha, "profile": job["profile"],
                       "episode_id": job["episode_id"], "checkpoint_sha256": item["model_sha"],
                       "files": {name: sha(stage / name) for name in sorted(PAYLOAD)}, "utc": utc()})
    publish(stage, parent / job["episode_id"])


def evaluate(out, manifest, manifest_sha, smoke_rows):
    from pcgrl_checkpoint import digest
    maps, cursors = load_pool()
    target = manifest["expected_new_episodes"]
    count = new_count = 0
    weights = []
    started = time.perf_counter()
    for profile in PROFILE:
        parent = out / "episodes" / profile
        parent.mkdir(parents=True, exist_ok=True)
        expected = {job["episode_id"] for job in manifest["new_episodes"] if job["profile"] == profile}
        require(all(p.is_dir() and p.name in expected for p in parent.iterdir()), f"Unexpected episode directory: {parent}")
    for item, probe in zip(manifest["new_models"], smoke_rows, strict=True):
        profile, seed = item["profile"], item["seed"]
        model, _, adam_sha = checked_model(item)
        before = legacy.weights_sha(model)
        require((probe["profile"], probe["seed"], probe["weights_sha256"], probe["adam_signature"])
                == (profile, seed, before, adam_sha), "Smoke evidence does not match loaded model")
        cached = CachedPolicy(model)
        proxy = SimpleNamespace(policy=cached)
        print(f"BEGIN {profile} seed={seed} {utc()}", flush=True)
        with environment_for(profile):
            for job in manifest["new_episodes"]:
                case = manifest["cases"][job["case"]]
                if job["profile"] != profile or case["seed"] != seed:
                    continue
                previous = committed(out, job, case, item, manifest_sha)
                count += 1
                if previous is not None:
                    continue
                group, map_id = case["group"], case["map_id"]
                row, trace, cdf = sampled_episode(profile, proxy, maps[group, map_id], cursors[group, map_id], case)
                commit(out, job, case, item, manifest_sha, row, trace, cdf)
                new_count += 1
                print(f"COMMIT {count}/{target} {profile}/{job['episode_id']} goal={row['success']} steps={row['steps']} "
                      f"seconds={row['wall_seconds']:.3f}", flush=True)
        require(legacy.weights_sha(model) == before and digest(model.policy.optimizer.state_dict()) == adam_sha,
                f"Inference mutated policy or Adam: {profile}/{seed}")
        cache_info = cached.get_distribution.cache_info()
        cached.get_distribution.cache_clear()
        weights.append({"profile": profile, "seed": seed, "weights_sha256": before, "adam_signature": adam_sha,
                        "weights_and_adam_unchanged": True, "cache_hits": cache_info.hits, "cache_misses": cache_info.misses})
        print(f"MODEL COMPLETE {profile} seed={seed} cache_hits={cache_info.hits} cache_misses={cache_info.misses}", flush=True)
    require(count == target == 5280, f"Evaluation processed {count}/{target} episodes")
    legacy.write_json(out / "evaluation_status.json", {"status": "COMPLETE", "complete": True, "completed": count,
                      "expected": target, "manifest_sha256": manifest_sha, "computed_this_invocation": new_count,
                      "skipped_this_invocation": count - new_count, "utc": utc(),
                      "wall_seconds": time.perf_counter() - started, "weight_checks": weights})
    print(f"COMPLETE {count}/{target}, new={new_count}, existing={count-new_count}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "smoke", "evaluate"))
    args = parser.parse_args()
    out = HERE
    manifest_path = out / "manifest.json"
    with legacy.OutputLock(out / "evaluator.lock"):
        try:
            if args.command == "preflight":
                manifest = preflight_manifest()
                if manifest_path.exists():
                    require(read_json(manifest_path) == manifest, "Existing immutable manifest differs")
                else:
                    legacy.write_json(manifest_path, manifest)
                legacy.write_json(out / "preflight.json", {"status": "PASS", "manifest_sha256": sha(manifest_path),
                                  "new_models": 12, "new_episode_keys": 5280, "earlier_models": 21,
                                  "prior_episode_keys_for_audit": 13200, "scope": manifest["preflight_scope"]})
                print("PREFLIGHT PASS: 12 terminal models, 5,280 new cases and 13,200 earlier keys.", flush=True)
                return 0
            manifest = read_json(manifest_path)
            verify_inputs(manifest)
            manifest_sha = sha(manifest_path)
            preflight = read_json(out / "preflight.json")
            require(preflight["status"] == "PASS" and preflight["manifest_sha256"] == manifest_sha, "Preflight mismatch")
            imports()
            if args.command == "smoke":
                rows = smoke(manifest)
                legacy.write_json(out / "smoke.json", {"status": "PASS", "manifest_sha256": manifest_sha, "models": rows})
            else:
                outcome = read_json(out / "smoke.json")
                require(outcome["status"] == "PASS" and outcome["manifest_sha256"] == manifest_sha, "Smoke mismatch")
                evaluate(out, manifest, manifest_sha, outcome["models"])
            return 0
        except Exception as error:
            legacy.write_json(out / f"{args.command}_failure_{time.time_ns()}.json",
                              {"status": "FAIL", "utc": utc(), "error": repr(error), "traceback": traceback.format_exc()})
            raise


if __name__ == "__main__":
    sys.exit(main())

"""Read-only Wide–Cnn2 inference using the pinned legacy episode procedure."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from zipfile import ZipFile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
LEGACY = PROJECT / "evaluation_10m_20m_v1"
SOURCE = PROJECT / "reproduction_binary"
TRAIN = PROJECT / "main_training_wide_cnn2"
OLD_AUDIT = PROJECT / "analysis_results_20261113_135458"
SEEDS = (42, 1042, 2042)
STEP = 20_480_000
AGENT = "ppo_20480000"
POOL = SOURCE / "protocol_lock/final_evaluation_inputs.npz"
sys.path[:0] = [str(PROJECT / "pcgrl_evaluation_v1"), str(OLD_AUDIT), str(TRAIN)]

import evaluate_pcgrl as legacy
from audit_pcgrl import read_json, sha, read_csv, episode_id


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(path):
    return Path(path).relative_to(PROJECT).as_posix()


def check_hash(path, wanted):
    actual = sha(path)
    require(actual == wanted, f"SHA-256 mismatch: {path}, expected {wanted}, found {actual}")
    return actual


def load_pool():
    import numpy as np
    with np.load(POOL, allow_pickle=False) as pool:
        maps, cursors = pool["maps"], pool["cursors_xy"]
    require(maps.shape == (3, 40, 14, 14) and maps.dtype == np.uint8
            and np.isin(maps, (0, 1)).all() and cursors.shape == (3, 40, 2), "Invalid frozen pool arrays")
    return maps, cursors


def terminal(run, seed, sources, hashes, baseline=None):
    from pcgrl_config import logical_hash
    cfg_path = run / "run.json"
    cfg = read_json(cfg_path)["config"]
    require((cfg["representation"], cfg["seed"], cfg["budget"]) == ("wide", seed, STEP), f"Wrong run: {run}")
    matches = []
    for path in (run / "sessions").glob("*/result.json"):
        row = read_json(path)
        if row["state"] == "COMPLETE" and row["timesteps"] == STEP:
            matches.append((path, row))
    require(len(matches) == 1, f"Expected one COMPLETE session: {run}")
    result_path, result = matches[0]
    folder = Path(result["checkpoint"]).resolve()
    require(folder.parent == run / "checkpoints", f"Terminal checkpoint outside run: {folder}")
    marker_path = folder / "COMMITTED.json"
    marker = read_json(marker_path)
    sig = marker["signatures"]
    require(marker["reason"] == "complete" and sig == result["signatures"]
            and (sig["timesteps"], sig["epochs"], sig["optimizer_steps"]) == (STEP, 12800, 51200)
            and marker["config_hash"] == logical_hash(cfg), f"Wrong checkpoint state: {folder}")
    for name in ("model.zip", "runtime.pkl"):
        path = folder / name
        hashes[relative(path)] = check_hash(path, marker["files"][name])
    for path in (cfg_path, result_path, marker_path):
        hashes[relative(path)] = sha(path)
    recorded = {name.replace("\\", "/"): digest for name, digest in marker["fingerprint"]["files"].items()}
    for name, digest in sources.items():
        if not name.endswith(".npz"):
            require(recorded.get(f"reproduction_binary/{name}") == digest, f"Checkpoint source differs: {folder}/{name}")
    if baseline:
        require(Path(baseline["path"]).resolve() == folder and baseline["model_sha"] == marker["files"]["model.zip"]
                and baseline["marker_sha"] == hashes[relative(marker_path)], f"Legacy checkpoint identity differs: {folder}")
    else:
        for name, digest in recorded.items():
            hashes[name] = check_hash(PROJECT / name, digest)
    if baseline is None:
        initial_states = [p for p in (run / "sessions").glob("*/initial_state.json")
                          if read_json(p)["signatures"]["timesteps"] == 0 and not read_json(p)["resumed"]]
        require(len(initial_states) == 1 and read_json(initial_states[0])["signatures"]["optimizer_steps"] == 0,
                f"No unique fresh initialization from step zero: {run}")
        hashes[relative(initial_states[0])] = sha(initial_states[0])
    with ZipFile(folder / "model.zip") as archive:
        data = json.loads(archive.read("data"))
    require(data["num_timesteps"] == STEP and data["seed"] == seed and data["n_envs"] == cfg["n_envs"],
            f"Model ZIP identity differs: {folder}")
    for name, value in cfg["ppo"].items():
        if name not in ("clip_range", "clip_range_vf"):
            require(data[name] == value, f"Config differs: {folder}/{name}")
    return dict(rep="wide", seed=seed, step=STEP, path=str(folder), model_sha=marker["files"]["model.zip"],
                runtime_sha=marker["files"]["runtime.pkl"], marker_sha=hashes[relative(marker_path)],
                weights_signature=sig["weights"], config=cfg, config_path=relative(cfg_path),
                versions=marker["fingerprint"]["versions"])


def build_manifest():
    legacy_manifest = read_json(LEGACY / "manifest.json")
    status = read_json(LEGACY / "evaluation_status.json")
    preflight = read_json(LEGACY / "preflight.json")
    smoke = read_json(LEGACY / "smoke.json")
    protocol_path = SOURCE / "protocol_lock/locked_protocol.json"
    protocol = read_json(protocol_path)
    ev = protocol["evaluation"]
    require(status["complete"] and status["completed"] == status["expected"] == 11880, "Legacy evaluation incomplete")
    require(preflight["status"] == smoke["status"] == "PASS" and smoke["manifest"] == legacy_manifest
            and preflight["checkpoints"] == legacy_manifest["checkpoints"]
            and preflight["source_hashes"] == legacy_manifest["source_hashes"], "Legacy preflight/smoke provenance mismatch")
    require(legacy_manifest["seeds"] == list(SEEDS) and legacy_manifest["budgets"] == ev["budgets"] == [i/10 for i in range(11)]
            and legacy_manifest["maps_per_run"] == ev["maps_per_model"] == 40 and ev["pool_runs"] == 3
            and legacy_manifest["device"] == "cpu", "Legacy design or inference device differs")
    require(legacy_manifest["sampling"] == "local PCG64 inverse CDF; same uniform prefix per run/map",
            "Legacy sampler differs")
    require(ev["trajectory_seeds"] == "4040000 + 1000*run_index + map_id"
            and ev["action_seeds"] == "3030000 + 1000*run_index + map_id"
            and ev["edit_limit"] == "max(int(p*196),1)" and ev["iteration_limit"] == "edit_limit*196"
            and ev["primary_success"] == "upstream regions==1 AND final_upstream_path-initial_upstream_path>=20",
            "Locked seed/budget/goal definitions differ")
    versions = {name: importlib.metadata.version(name) for name in legacy_manifest["versions"]}
    require(versions == legacy_manifest["versions"] and platform.python_version() == legacy_manifest["python"],
            "Inference versions differ from legacy")
    for name, digest in legacy_manifest["source_hashes"].items():
        check_hash(SOURCE / name, digest)
    check_hash(POOL, ev["map_pool_sha256"])
    check_hash(Path(legacy.__file__), legacy_manifest["script_sha"])
    prior = read_json(OLD_AUDIT / "KIEM_TRA_TOAN_VEN.json")
    require(prior["status"] == "PASS" and prior["recomputed"] == 11880 and not prior["issues"], "Previous audit invalid")
    previous_hashes = read_json(OLD_AUDIT / "DAU_VAO_VA_PHIEN_BAN.json")["input_files_sha256"]
    for path in (LEGACY / "manifest.json", LEGACY / "episodes.csv", Path(legacy.__file__), POOL, protocol_path):
        check_hash(path, previous_hashes[str(path.relative_to(PROJECT))])
    package = read_json(OLD_AUDIT / "HASH_GOI_BAO_CAO.json")["sha256"]
    for name in ("audit_pcgrl.py", "HASH_EPISODE.csv", "KIEM_TRA_TOAN_VEN.json"):
        check_hash(OLD_AUDIT / name, package[name])
    hashes = {relative(SOURCE / name): digest for name, digest in legacy_manifest["source_hashes"].items()}
    for path in (Path(legacy.__file__), *LEGACY.glob("*.json"), LEGACY / "episodes.csv",
                 *(OLD_AUDIT / name for name in ("audit_pcgrl.py", "HASH_EPISODE.csv", "KIEM_TRA_TOAN_VEN.json",
                                                 "HASH_GOI_BAO_CAO.json", "DAU_VAO_VA_PHIEN_BAN.json"))):
        hashes[relative(path)] = sha(path)
    campaign = TRAIN / "campaigns/wide_cnn2_20m"
    official = PROJECT / "main_training_extend_20m/campaigns/binary_20m_continuation"
    new_runs = [campaign / f"wide_seed_{seed}" for seed in SEEDS]
    design = read_json(campaign / "campaign.json")
    hashes[relative(campaign / "campaign.json")] = sha(campaign / "campaign.json")
    require(design["runs"] == list(map(str, new_runs)) and design["total_budget"] == 3 * STEP, "Unexpected Wide–Cnn2 campaign")
    baseline_items, new_items = [], []
    for seed, run in zip(SEEDS, new_runs):
        candidates = [x for x in legacy_manifest["checkpoints"] if (x["rep"], x["seed"], x["step"]) == ("wide", seed, STEP)]
        require(len(candidates) == 1, f"Legacy terminal checkpoint missing/duplicated: {seed}")
        baseline = terminal(official / f"wide_seed_{seed}", seed, legacy_manifest["source_hashes"], hashes, candidates[0])
        new = terminal(run, seed, legacy_manifest["source_hashes"], hashes)
        for field in ("ppo", "n_envs", "runtime", "device", "budget"):
            require(baseline["config"][field] == new["config"][field], f"Training setting differs: {seed}/{field}")
        require(new["versions"] == baseline["versions"] == versions, f"Checkpoint training versions differ: {seed}")
        baseline_items.append(baseline)
        new_items.append(new)

    maps, _ = load_pool()
    selected = {}
    for row in read_csv(LEGACY / "episodes.csv"):
        if row["agent"] not in ("random", AGENT) or row["rep"] != "wide":
            continue
        eid = row["episode_id"]
        require(eid not in selected, f"Duplicate legacy CSV ID: {eid}")
        selected[eid] = row
    trace_rows = read_csv(OLD_AUDIT / "HASH_EPISODE.csv")
    prior_hash_by_id = {row["episode_id"]: row for row in trace_rows}
    require(len(prior_hash_by_id) == len(trace_rows) == 11880, "Duplicate/missing prior trace hashes")
    jobs = []
    for group, seed in enumerate(SEEDS):
        for budget in ev["budgets"]:
            for map_id in range(40):
                pct = round(budget * 100)
                expected = dict(seed=seed, budget=budget, map_id=map_id,
                                trajectory_seed=4040000 + group * 1000 + map_id,
                                action_seed=3030000 + group * 1000 + map_id,
                                max_changes=max(int(budget * 196), 1),
                                initial_map_sha=legacy.digest_array(maps[group, map_id]))
                expected["max_iterations"] = expected["max_changes"] * 196
                refs = {}
                for agent, name in ((AGENT, "fullyconv2"), ("random", "random")):
                    eid = episode_id(agent, "wide", seed, pct, map_id)
                    row = selected.pop(eid)
                    for field, value in expected.items():
                        actual = type(value)(row[field])
                        require(actual == value, f"Legacy pairing mismatch: {eid}/{field}")
                    checkpoint_sha = baseline_items[group]["model_sha"] if agent == AGENT else "none"
                    require(row["checkpoint_sha"] == checkpoint_sha and int(row["checkpoint_step"]) == (STEP if agent == AGENT else 0),
                            f"Legacy episode checkpoint mismatch: {eid}")
                    folder = LEGACY / "episodes" / eid
                    evidence = prior_hash_by_id[eid]
                    check_hash(folder / "result.json", evidence["result_sha256"])
                    check_hash(folder / "trace.npz", evidence["trace_sha256"])
                    require(read_json(folder / "result.json")["artifact_sha"] == evidence["trace_sha256"],
                            f"Legacy commit checksum mismatch: {eid}")
                    refs[name] = dict(evidence)
                jobs.append(dict(expected, episode_id=episode_id(AGENT, "wide", seed, pct, map_id),
                                 cnn2_model_sha=new_items[group]["model_sha"], references=refs))
    require(not selected and len(jobs) == len({job["episode_id"] for job in jobs}) == 1320,
            "Unexpected paired design size or extra legacy rows")
    return dict(schema=1, experiment="Wide–Cnn2 versus Wide–FullyConv2 at 20480000", device="cpu", versions=versions,
                python=platform.python_version(), expected_new_episodes=1320, legacy_paired_episodes=2640,
                new_checkpoints=new_items, baseline_checkpoints=baseline_items, jobs=jobs, input_sha256=hashes,
                evaluator_sha256=sha(Path(__file__)), sampler=legacy_manifest["sampling"],
                final_pool_previously_evaluated=True)


def imports():
    legacy.imports(SOURCE)
    from wide_cnn2 import FixedWidePadding, WideCnn2Network
    from policies import WideCNN
    return FixedWidePadding, WideCnn2Network, WideCNN


def checked_model(item, cnn2, types):
    from pcgrl_checkpoint import digest
    folder = Path(item["path"])
    check_hash(folder / "model.zip", item["model_sha"])
    check_hash(folder / "COMMITTED.json", item["marker_sha"])
    model = legacy.load_model(item, "cpu")
    expected_shape = (1, 28, 28) if cnn2 else (1, 14, 14)
    require(model.observation_space.shape == expected_shape and model.action_space.n == 392
            and model.policy.normalize_images is False and type(model.policy.network) is types[1 if cnn2 else 2],
            f"Policy observation/network mismatch: {folder}")
    require(digest(model.policy.state_dict()) == item["weights_signature"], f"Weight state differs from COMMITTED: {folder}")
    count = sum(parameter.numel() for parameter in model.policy.parameters())
    require(count == (782153 if cnn2 else 247171) and not hasattr(model.policy.network, "q"), f"Unexpected parameter count: {folder}")
    require(model.seed == item["seed"], f"Wrong seed loaded: {folder}")
    require(model.policy.optimizer.param_groups[0]["eps"] == 1e-5, f"Unexpected Adam epsilon: {folder}")
    for name in ("clip_range", "clip_range_vf"):
        require(getattr(model, name)(1.0) == item["config"]["ppo"][name], f"Incorrect loaded clipping: {folder}/{name}")
    return model


def with_padding(types):
    original = legacy.make_env

    def make(rep, **kwargs):
        require(rep == "wide", "Expected Wide")
        return types[0](original(rep, **kwargs))

    legacy.make_env = make
    return original


def smoke(manifest):
    types = imports()
    np, torch = legacy.np, legacy.torch
    initial = np.random.default_rng(991130).integers(0, 2, (14, 14), dtype=np.uint8)
    original = legacy.make_env
    padded = types[0](original("wide", change_percentage=.2))
    raw = original("wide", change_percentage=.2)
    try:
        obs, info = padded.reset(seed=991131, options={"initial_map": initial})
        raw_obs, raw_info = raw.reset(seed=991131, options={"initial_map": initial})
        require(info == raw_info and np.array_equal(obs, np.pad(raw_obs, ((0, 0), (7, 7), (7, 7)), constant_values=1)),
                "Wrong observation center/padding")
        for i in range(392):
            y, x, tile = np.unravel_index(i, (14, 14, 2))
            mapped = padded.env.env.action(i)
            require(np.array_equal(mapped, [x, y, tile]) and padded.env.env.reverse_action(mapped) == i,
                    f"Action index mismatch: {i}")
        for action in np.random.default_rng(991132).integers(392, size=1000):
            a, *transition = raw.step(int(action))
            b, *other = padded.step(int(action))
            require(transition == other and np.array_equal(b, np.pad(a, ((0, 0), (7, 7), (7, 7)), constant_values=1)),
                    "Wrapper changes transition or observation")
            if transition[1] or transition[2]:
                break
        else:
            raise ValueError("Probe did not reach a terminal transition")
    finally:
        padded.close()
        raw.close()
    results = []
    maps, cursors = load_pool()
    # Reproduce one predeclared legacy trajectory per seed to test inference compatibility.
    for group, (baseline, new) in enumerate(zip(manifest["baseline_checkpoints"], manifest["new_checkpoints"])):
        seed = new["seed"]
        model = checked_model(baseline, False, types)
        weight_hash = legacy.weights_sha(model)
        ref_id = episode_id(AGENT, "wide", seed, 20, 0)
        row, arrays = legacy.episode("wide", model, maps[group, 0], cursors[group, 0], .2,
                                     4040000 + group * 1000, 3030000 + group * 1000)
        with np.load(LEGACY / "episodes" / ref_id / "trace.npz", allow_pickle=False) as ref:
            require(all(np.array_equal(ref[key], value) for key, value in arrays.items()), f"Legacy inference replay differs: {ref_id}")
        require(weight_hash == legacy.weights_sha(model), f"Legacy inference changed weights: {seed}")
        del model
        legacy.make_env = original
        with_padding(types)
        try:
            model = checked_model(new, True, types)
            weight_hash = legacy.weights_sha(model)
            with torch.inference_mode():
                tensor, _ = model.policy.obs_to_tensor(obs)
                network = model.policy.network
                features = tensor
                for layer, shape in zip(network.convs.values(), ((32, 13, 13), (64, 6, 6), (64, 4, 4))):
                    features = torch.relu(layer(features))
                    require(tuple(features.shape[1:]) == shape, f"Cnn2 convolution shape mismatch: {seed}")
                flattened = features.permute(0, 2, 3, 1).reshape(1, 1024)
                hidden = torch.relu(network.fc(flattened))
                logits, values = network(tensor)
                require(logits.shape == (1, 392) and values.shape == (1, 1)
                        and torch.equal(logits, network.pi(hidden)) and torch.equal(values, network.vf(hidden))
                        and torch.isfinite(logits).all() and torch.isfinite(values).all(), f"Flatten/head mismatch: {seed}")
            a, aa = legacy.episode("wide", model, initial, None, .2, 991131, 991132)
            b, bb = legacy.episode("wide", model, initial, None, .2, 991131, 991132)
            require(all(np.array_equal(aa[key], bb[key]) for key in aa)
                    and all(a[key] == b[key] for key in a if key != "wall_seconds"), f"Smoke repeatability differs: {seed}")
            require(weight_hash == legacy.weights_sha(model), f"Smoke changed weights: {seed}")
            results.append(dict(seed=seed, status="PASS", cnn2_parameters=782153, fullyconv2_parameters=247171,
                                legacy_probe=ref_id, legacy_trace_exact=True, cnn2_repeatable=True,
                                cnn2_smoke_steps=a["steps"], weight_sha=weight_hash))
            print(f"SMOKE PASS seed={seed} old probe {row['steps']} actions, Cnn2 probe {a['steps']} actions", flush=True)
        finally:
            legacy.make_env = original
    return results


def evaluate(out, manifest):
    types = imports()
    np = legacy.np
    maps, cursors = load_pool()
    with_padding(types)
    records = out / "episodes"
    records.mkdir(exist_ok=True)
    expected = {job["episode_id"] for job in manifest["jobs"]}
    for folder in records.iterdir():
        require(folder.is_dir() and folder.name in expected, f"Unexpected committed artifact: {folder}")
    count = 0
    for group, item in enumerate(manifest["new_checkpoints"]):
        model = checked_model(item, True, types)
        before = legacy.weights_sha(model)
        for job in manifest["jobs"]:
            if job["seed"] != item["seed"]:
                continue
            eid = job["episode_id"]
            dest = records / eid
            if dest.exists():
                row = read_json(dest / "result.json")
                for field in ("seed", "budget", "map_id", "action_seed", "trajectory_seed", "initial_map_sha", "episode_id"):
                    require(row[field] == job[field], f"Committed identity mismatch: {eid}/{field}")
                require(row["checkpoint_sha"] == item["model_sha"] and row["checkpoint_step"] == STEP
                        and row["agent"] == AGENT and row["rep"] == "wide"
                        and {p.name for p in dest.iterdir()} == {"result.json", "trace.npz", "before_after.png"},
                        f"Incomplete or incompatible committed episode: {eid}")
                check_hash(dest / "trace.npz", row["artifact_sha"])
            else:
                row, arrays = legacy.episode("wide", model, maps[group, job["map_id"]], cursors[group, job["map_id"]],
                                             job["budget"], job["trajectory_seed"], job["action_seed"])
                temp = out / "pending" / f"{eid}_{time.time_ns()}"
                temp.mkdir(parents=True)
                trace = temp / "trace.npz"
                np.savez_compressed(trace, **arrays)
                pair = np.concatenate([arrays["initial"], np.ones((14, 1), dtype=np.uint8), arrays["final"]], axis=1)
                legacy.Image.fromarray(((1 - pair) * 255).astype(np.uint8)).resize(
                    (464, 224), resample=legacy.Image.Resampling.NEAREST).save(temp / "before_after.png")
                row.update(agent=AGENT, rep="wide", seed=item["seed"], map_id=job["map_id"], checkpoint_step=STEP,
                           checkpoint_sha=item["model_sha"], episode_id=eid, artifact_sha=sha(trace))
                legacy.write_json(temp / "result.json", row)
                os.replace(temp, dest)
                print(f"COMMIT {count + 1}/1320 {eid} goal={row['success']} actions={row['steps']}", flush=True)
            count += 1
        require(legacy.weights_sha(model) == before, f"Full inference changed weights: {item['seed']}")
        print(f"SEED COMPLETE {item['seed']} weights_sha={before}", flush=True)
    require(count == 1320, f"Wrong episode count: {count}")
    legacy.write_json(out / "evaluation_status.json", dict(status="COMPLETE", complete=True, completed=count,
                      expected=1320, weights_unchanged_all_seeds=True, manifest_sha256=sha(out / "manifest.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "smoke", "evaluate"))
    args = parser.parse_args()
    out = HERE
    with legacy.OutputLock(out / "evaluator.lock"):
        if args.command == "preflight":
            manifest = build_manifest()
            if (out / "manifest.json").exists():
                require(read_json(out / "manifest.json") == manifest, "Existing manifest differs")
            else:
                legacy.write_json(out / "manifest.json", manifest)
            legacy.write_json(out / "preflight.json", dict(status="PASS", expected_new_episodes=1320,
                              paired_legacy_episodes=2640, manifest_sha256=sha(out / "manifest.json")))
            print("PREFLIGHT PASS 1320 new jobs; 2640 verified legacy episodes", flush=True)
        else:
            manifest_path = out / "manifest.json"
            manifest = read_json(manifest_path)
            require(sha(Path(__file__)) == manifest["evaluator_sha256"], "Evaluator changed")
            for name, digest in manifest["input_sha256"].items():
                check_hash(PROJECT / name, digest)
            manifest_sha = sha(manifest_path)
            require(read_json(out / "preflight.json")["manifest_sha256"] == manifest_sha, "Preflight manifest mismatch")
            if args.command == "smoke":
                results = smoke(manifest)
                legacy.write_json(out / "smoke.json", dict(status="PASS", manifest_sha256=manifest_sha, results=results))
            else:
                checked = read_json(out / "smoke.json")
                require(checked["status"] == "PASS" and checked["manifest_sha256"] == manifest_sha, "Smoke evidence mismatch")
                evaluate(out, manifest)


if __name__ == "__main__":
    main()

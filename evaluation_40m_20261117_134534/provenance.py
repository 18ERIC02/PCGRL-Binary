"""Bind 40M terminal models and earlier evaluation artifacts to the frozen design."""
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SOURCE = PROJECT / "reproduction_binary"
LEGACY = PROJECT / "evaluation_10m_20m_v1"
EARLIER_AUDIT = PROJECT / "analysis_results_20261113_135458"
WIDE_EVAL = PROJECT / "evaluation_wide_cnn2_20261114_180232"
WIDE_TRAIN = PROJECT / "main_training_wide_cnn2"
TRAIN40 = PROJECT / "main_training_extend_40m"
CAMPAIGN = TRAIN40 / "campaigns/binary_40m_continuation"
POOL = SOURCE / "protocol_lock/final_evaluation_inputs.npz"
PROTOCOL = SOURCE / "protocol_lock/locked_protocol.json"
SEEDS = (42, 1042, 2042)
BUDGETS = tuple(range(0, 101, 10))
FINAL = 40_960_000
MIDDLE = 20_480_000
EARLY = 10_240_000
RANDOM = 0
PROFILE = {
    "narrow_cnn2": dict(rep="narrow", variant="snapshot", shape=[1, 28, 28], actions=3, total=584135, active=582596),
    "turtle_cnn2": dict(rep="turtle", variant="snapshot", shape=[1, 28, 28], actions=6, total=587213, active=584135),
    "wide_fullyconv2": dict(rep="wide", variant="snapshot", shape=[1, 14, 14], actions=392, total=247171, active=247171),
    "wide_cnn2": dict(rep="wide", variant="wide_cnn2_fixed_padding", shape=[1, 28, 28], actions=392, total=782153, active=782153),
}
STANDARD = {PROFILE[profile]["rep"]: profile for profile in PROFILE if profile != "wide_cnn2"}
SAMPLER = "local PCG64 inverse CDF; same uniform prefix per run/map"
sys.path[:0] = [str(PROJECT / "pcgrl_evaluation_v1"), str(EARLIER_AUDIT)]
import evaluate_pcgrl as legacy
from audit_pcgrl import array_hash, episode_id, read_csv, read_json, sha


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def relative(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def versions():
    return {"python": platform.python_version(), "libraries": {
        package: importlib.metadata.version(package)
        for package in ("numpy", "torch", "gymnasium", "stable-baselines3")
    }}


def check_sha(path, expected):
    actual = sha(path)
    require(actual == expected, f"SHA-256 differs: {path} expected={expected}, got={actual}")
    return actual


def freeze(hashes, path, expected=None):
    path = Path(path)
    digest = sha(path) if expected is None else check_sha(path, expected)
    name = relative(path)
    require(hashes.get(name, digest) == digest, f"Inconsistent hash commitments for {name}")
    hashes[name] = digest
    return digest


def config_hash(config):
    import hashlib
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def episode_name(profile, milestone, seed, budget_pct, map_id):
    agent = f"ppo_{milestone}" if milestone else "random"
    return episode_id(agent, PROFILE[profile]["rep"], seed, budget_pct, map_id)


def load_pool():
    import numpy as np

    with np.load(POOL, allow_pickle=False) as archive:
        maps, cursors = archive["maps"], archive["cursors_xy"]
    require(maps.shape == (3, 40, 14, 14) and maps.dtype == np.uint8 and np.isin(maps, (0, 1)).all()
            and cursors.shape == (3, 40, 2) and cursors.dtype.kind in "iu"
            and ((cursors >= 0) & (cursors < 14)).all(), "Frozen pool is malformed")
    return maps, cursors


def cases_for_pool():
    maps, cursors = load_pool()
    pool_hashes = {array_hash(array) for group in maps for array in group}
    require(len(pool_hashes) == 120, "Frozen pool map identities are not distinct")
    cases = []
    for group, seed in enumerate(SEEDS):
        for budget in BUDGETS:
            cap = max(int(budget / 100 * 196), 1)
            for map_id in range(40):
                cases.append({"group": group, "seed": seed, "budget_pct": budget, "budget": budget / 100,
                    "map_id": map_id, "initial_map_sha": array_hash(maps[group, map_id]),
                    "pool_cursor_xy": cursors[group, map_id].tolist(), "max_changes": cap,
                    "max_iterations": cap * 196, "trajectory_seed": 4040000 + 1000 * group + map_id,
                    "action_seed": 3030000 + 1000 * group + map_id})
    return cases


def index(rows, fields):
    table = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in table, f"Duplicate {fields}: {key}")
        table[key] = row
    return table


def older_evidence(hashes, protocol):
    old = read_json(LEGACY / "manifest.json")
    wide = read_json(WIDE_EVAL / "manifest.json")
    lib = versions()
    ev = protocol["evaluation"]
    for key, expected in {
        "pool": "protocol_lock/final_evaluation_inputs.npz", "maps_per_model": 40, "pool_runs": 3,
        "budgets": [b / 100 for b in BUDGETS], "edit_limit": "max(int(p*196),1)", "iteration_limit": "edit_limit*196",
        "action_seeds": "3030000 + 1000*run_index + map_id",
        "trajectory_seeds": "4040000 + 1000*run_index + map_id",
        "policy_sampling": "stochastic categorical, local seeded Generator inverse CDF; deterministic=False",
        "primary_success": "upstream regions==1 AND final_upstream_path-initial_upstream_path>=20",
        "bfs_success": "regions==1 AND final_exact_diameter-initial_exact_diameter>=20; supplement only",
    }.items():
        require(ev[key] == expected, f"Locked evaluation protocol differs at {key}")
    require(old["versions"] == wide["versions"] == lib["libraries"]
            and old["python"] == wide["python"] == lib["python"] and old["device"] == wide["device"] == "cpu",
            "Old evaluation library or inference device mismatch")
    require(old["budgets"] == ev["budgets"] and old["seeds"] == list(SEEDS) and old["maps_per_run"] == 40
            and old["sampling"] == wide["sampler"] == SAMPLER, "Old evaluation design/sampler differs")
    freeze(hashes, POOL, ev["map_pool_sha256"])
    require(old["source_hashes"]["protocol_lock/final_evaluation_inputs.npz"] == ev["map_pool_sha256"],
            "Legacy pool hash differs")
    for name, digest in old["source_hashes"].items():
        path = SOURCE / name
        require(wide["input_sha256"].get(relative(path)) == digest, f"Wide–Cnn2 evaluation source differs at {name}")
        freeze(hashes, path, digest)
    freeze(hashes, Path(legacy.__file__), old["script_sha"])
    freeze(hashes, WIDE_EVAL / "evaluate.py", wide["evaluator_sha256"])
    require(wide["input_sha256"].get(relative(Path(legacy.__file__))) == old["script_sha"], "Wide sampler source differs")
    for root, expected_count in ((LEGACY, 11880), (WIDE_EVAL, 1320)):
        status = read_json(root / "evaluation_status.json")
        require(status["complete"] is True and status["completed"] == status["expected"] == expected_count,
                f"Incomplete earlier evaluation: {root}")
        smoke = read_json(root / "smoke.json")
        preflight = read_json(root / "preflight.json")
        require(smoke["status"] == preflight["status"] == "PASS", f"Earlier technical checks failed: {root}")
        if root == LEGACY:
            require(smoke["manifest"] == old and preflight["checkpoints"] == old["checkpoints"]
                    and preflight["source_hashes"] == old["source_hashes"], "Legacy manifest binding differs")
        else:
            digest = sha(root / "manifest.json")
            require(all(doc["manifest_sha256"] == digest for doc in (status, smoke, preflight)), "Wide manifest binding differs")
        for name in ("manifest.json", "evaluation_status.json", "smoke.json", "preflight.json"):
            freeze(hashes, root / name)

    pack = read_json(EARLIER_AUDIT / "HASH_GOI_BAO_CAO.json")["sha256"]
    for name in ("KIEM_TRA_TOAN_VEN.json", "DAU_VAO_VA_PHIEN_BAN.json", "HASH_EPISODE.csv", "audit_pcgrl.py"):
        freeze(hashes, EARLIER_AUDIT / name, pack[name])
    audit = read_json(EARLIER_AUDIT / "KIEM_TRA_TOAN_VEN.json")
    require(audit["status"] == "PASS" and not audit["issues"] and audit["recomputed"] == 11880,
            "Original baseline audit is incomplete")
    expected = {name.replace("\\", "/"): digest for name, digest in
                read_json(EARLIER_AUDIT / "DAU_VAO_VA_PHIEN_BAN.json")["input_files_sha256"].items()}
    freeze(hashes, LEGACY / "manifest.json", expected[relative(LEGACY / "manifest.json")])
    freeze(hashes, LEGACY / "episodes.csv", expected[relative(LEGACY / "episodes.csv")])

    wide_pack = read_json(WIDE_EVAL / "bundle_sha256.json")
    for name in ("manifest.json", "audit.json", "episode_hashes.csv", "episodes_recomputed.csv", "evaluate.py"):
        freeze(hashes, WIDE_EVAL / name, wide_pack[name])
    wide_audit = read_json(WIDE_EVAL / "audit.json")
    require(wide_audit["status"] == "PASS" and not wide_audit["issues"]
            and wide_audit["episode_counts"]["cnn2"] == 1320
            and wide_audit["manifest_sha256"] == sha(WIDE_EVAL / "manifest.json"), "Wide–Cnn2 audit is incomplete")
    return old, wide


def verify_checkpoint(hashes, folder, seed, step, profile, *, config=None, earlier=None, checked_sources):
    folder = Path(folder).resolve()
    marker = read_json(folder / "COMMITTED.json")
    sig = marker["signatures"]
    require(marker["schema"] == 1 and marker["reason"] == "complete"
            and (sig["timesteps"], sig["epochs"], sig["optimizer_steps"]) == (step, step // 6400 * 4, step // 6400 * 16),
            f"Invalid terminal marker for {profile}/{seed}/{step}: {folder}")
    mark = freeze(hashes, folder / "COMMITTED.json", earlier and earlier["marker_sha"])
    require(set(marker["files"]) == {"model.zip", "runtime.pkl"}, f"Missing checkpoint payload: {folder}")
    for name, digest in marker["files"].items():
        freeze(hashes, folder / name, digest)
    if earlier:
        require(earlier["model_sha"] == marker["files"]["model.zip"], f"Previously evaluated ZIP differs: {folder}")
    recorded_sources = {name.replace("\\", "/"): digest for name, digest in marker["fingerprint"]["files"].items()}
    for name, digest in checked_sources.items():
        if not name.endswith(".npz"):
            require(recorded_sources.get("reproduction_binary/" + name) == digest, f"Checkpoint fingerprint differs: {folder}/{name}")
    lib = versions()
    require(marker["fingerprint"]["versions"] == lib["libraries"] and marker["fingerprint"]["python"] == lib["python"],
            f"Checkpoint library version differs: {folder}")
    with ZipFile(folder / "model.zip") as archive:
        data = json.loads(archive.read("data"))
    require((data["seed"], data["num_timesteps"], data["_total_timesteps"], data["_n_updates"], data["n_envs"])
            == (seed, step, step, step // 6400 * 4, 50), f"ZIP counters or seed differ: {folder}")
    if config is not None:
        require(marker["config_hash"] == config_hash(config), f"Configuration hash differs: {folder}")
        for name, value in config["ppo"].items():
            if name in ("clip_range", "clip_range_vf"):
                require(data[name]["value_schedule"] == f"ConstantSchedule(val={value})", f"Unexpected schedule: {folder}/{name}")
            else:
                require(data[name] == value, f"PPO config differs: {folder}/{name}")
    wanted = PROFILE[profile]
    kwargs = data["policy_kwargs"]
    require(kwargs.get("representation", "wide") == wanted["rep"]
            and kwargs.get("cnn_variant", wanted["variant"]) == wanted["variant"]
            and data["policy_class"]["__module__"] == ("wide_cnn2" if profile == "wide_cnn2" else "policies"),
            f"ZIP policy identity differs: {folder}")
    require(kwargs["optimizer_kwargs"] == {"eps": 1e-5, "betas": [.9, .999], "weight_decay": 0},
            f"Adam config differs: {folder}")
    return {"profile": profile, "rep": wanted["rep"], "seed": seed, "step": step, "path": relative(folder),
            "marker_sha": mark, "model_sha": marker["files"]["model.zip"], "runtime_sha": marker["files"]["runtime.pkl"],
            "signatures": sig}, marker


def terminal_models(hashes, old, wide):
    campaign_path = CAMPAIGN / "manifest.json"
    campaign = read_json(campaign_path)
    campaign_sha = freeze(hashes, campaign_path)
    ready = read_json(TRAIN40 / "READINESS.json")
    freeze(hashes, TRAIN40 / "READINESS.json")
    require(ready["status"] == "READY" and ready["production_manifest_sha256"] == campaign_sha and
            campaign["mode"] == "production" and campaign["starting_step"] == MIDDLE and campaign["target_step"] == FINAL,
            "Wrong production campaign or readiness evidence")
    for name, digest in ready["fingerprint"]["files"].items():
        freeze(hashes, PROJECT / name, digest)
    jobs = index(campaign["jobs"], ("profile", "seed"))
    require(set(jobs) == {(p, s) for p in PROFILE for s in SEEDS}, "Production run keys differ")
    queue_completions = {}
    for path in (CAMPAIGN / "supervisors").glob("*/campaign.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["event"] == "verified_complete":
                queue_completions[entry["run_id"], str(Path(entry["checkpoint"]).resolve())] = path
    models = []
    for profile in PROFILE:
        for seed in SEEDS:
            job = jobs[profile, seed]
            run = CAMPAIGN / "runs" / f"{profile}_seed_{seed}"
            cfg = job["config"]
            require(job["run_id"] == run.name and job["end_step"] == cfg["budget"] == FINAL
                    and cfg["seed"] == seed and cfg["representation"] == PROFILE[profile]["rep"]
                    and cfg["variant"] == PROFILE[profile]["variant"] and cfg["n_envs"] == 50
                    and cfg["device"] == "cuda" and cfg["runtime"] == "DummyVecEnv"
                    and cfg["ppo"] == job["source"]["source_config"]["ppo"]
                    and read_json(run / "run.json") == job, f"Actual run config mismatch: {run}")
            freeze(hashes, run / "run.json")
            sessions = []
            for result_path in (run / "sessions").glob("*/result.json"):
                result = read_json(result_path)
                if result["state"] == "COMPLETE" and result["timesteps"] == FINAL:
                    sessions.append((result_path, result))
            require(len(sessions) == 1, f"Expected one terminal COMPLETE result: {run}")
            result_path, result = sessions[0]
            folder = Path(result["checkpoint"]).resolve()
            exit_path = result_path.with_name("process_exit.json")
            exit_record = read_json(exit_path)
            require(folder.parent == run / "checkpoints" and result["reason"] == "complete"
                    and result["rounds"] == 6400 and exit_record["wait_returned"] is True and exit_record["exit_code"] == 0,
                    f"Invalid terminal result/exit: {result_path}")
            item, marker = verify_checkpoint(hashes, folder, seed, FINAL, profile, config=cfg, checked_sources=old["source_hashes"])
            require(marker["run_id"] == run.name and marker["manifest_sha256"] == campaign_sha
                    and marker["source_marker_sha256"] == job["source"]["marker_sha256"]
                    and marker["fingerprint"] == ready["fingerprint"] and marker["signatures"] == result["signatures"],
                    f"Checkpoint does not link to completed run: {folder}")
            init_path = result_path.with_name("initial_state.json")
            init = read_json(init_path)
            require(result["pid"] == init["pid"] and result["timesteps"] == result["start_step"] + result["added_transitions"]
                    and init["signatures"]["timesteps"] == result["start_step"], f"Terminal progress mismatch: {result_path}")
            if init["from_20m_source"]:
                require(Path(init["source_checkpoint"]).resolve() == PROJECT / job["source"]["checkpoint"]
                        and init["source_marker_sha256"] == job["source"]["marker_sha256"]
                        and all(value == init["signatures"][name] for name, value in
                                job["source"]["weights_and_runtime_signatures"].items() if name != "model_runtime"),
                        f"Terminal session lineage differs: {init_path}")
            for path in (result_path, exit_path, init_path, queue_completions[run.name, str(folder)]):
                freeze(hashes, path)
            models.append(dict(item, config=cfg, run_id=run.name, completion=relative(result_path),
                               source_20m_marker_sha=marker["source_marker_sha256"]))
    references = []
    catalog = [(STANDARD[row["rep"]], row) for row in old["checkpoints"]]
    catalog += [("wide_cnn2", row) for row in wide["new_checkpoints"]]
    identities = index([{"profile": p, **row} for p, row in catalog], ("profile", "seed", "step"))
    expected = {(p, s, m) for p in PROFILE for s in SEEDS for m in (EARLY, MIDDLE) if m != EARLY or p != "wide_cnn2"}
    require(set(identities) == expected, "Earlier checkpoint inventory differs")
    source_by_key = {(job["profile"], job["seed"]): job["source"] for job in campaign["jobs"]}
    for (profile, seed, step), earlier in sorted(identities.items()):
        folder = Path(earlier["path"])
        item, marker = verify_checkpoint(hashes, folder, seed, step, profile, earlier=earlier, checked_sources=old["source_hashes"])
        if step == MIDDLE:
            source = source_by_key[profile, seed]
            require(item["path"] == source["checkpoint"] and item["marker_sha"] == source["marker_sha256"]
                    and item["model_sha"] == source["model_sha256"] and item["runtime_sha"] == source["runtime_sha256"],
                    f"Compared checkpoint differs from the source of the 40M continuation: {profile}/{seed}")
        references.append(item)
    return models, references


def reference_episodes(hashes, cases, models):
    catalogs = [
        (LEGACY, read_csv(LEGACY / "episodes.csv"), read_csv(EARLIER_AUDIT / "HASH_EPISODE.csv")),
        (WIDE_EVAL, [r for r in read_csv(WIDE_EVAL / "episodes_recomputed.csv") if r["architecture"] == "cnn2"],
         [r for r in read_csv(WIDE_EVAL / "episode_hashes.csv") if r["architecture"] == "cnn2"]),
    ]
    lookup = {(m["profile"], m["seed"], m["step"]): m["model_sha"] for m in models}
    case_by_key = {(c["seed"], c["budget_pct"], c["map_id"]): c for c in cases}
    found = []
    for root, rows, hash_rows in catalogs:
        rows_by_id = index(rows, ("episode_id",))
        old_hashes = index(hash_rows, ("episode_id",))
        expected_n = 11880 if root == LEGACY else 1320
        require(set(rows_by_id) == set(old_hashes) and len(rows_by_id) == expected_n, f"Wrong old episode/trace index: {root}")
        actual_names = {path.name for path in (root / "episodes").iterdir()}
        require(actual_names == {key[0] for key in rows_by_id}, f"Unexpected earlier committed set: {root}")
        for (eid,), row in rows_by_id.items():
            profile = STANDARD[row["rep"]] if root == LEGACY else "wide_cnn2"
            step, seed, budget, map_id = int(row["checkpoint_step"]), int(row["seed"]), round(float(row["budget"]) * 100), int(row["map_id"])
            c = case_by_key[seed, budget, map_id]
            require(eid == episode_name(profile, step, seed, budget, map_id) and row["rep"] == PROFILE[profile]["rep"]
                    and row["agent"] == (f"ppo_{step}" if step else "random")
                    and row["checkpoint_sha"] == (lookup[profile, seed, step] if step else "none"),
                    f"Earlier model/episode identity differs: {root}/{eid}")
            for field in ("budget", "trajectory_seed", "action_seed", "initial_map_sha", "max_changes", "max_iterations"):
                expected = c[field]
                require(type(expected)(row[field]) == expected, f"Earlier pairing differs: {root}/{eid}/{field}")
            expected_hash = old_hashes[eid,]
            found.append({"profile": profile, "step": step, "seed": seed, "budget_pct": budget, "map_id": map_id,
                          "episode_id": eid, "root": relative(root), "trace_sha256": expected_hash["trace_sha256"],
                          "result_sha256": expected_hash["result_sha256"]})
    keys = index(found, ("profile", "step", "seed", "budget_pct", "map_id"))
    expected = {(p, m, c["seed"], c["budget_pct"], c["map_id"]) for p in PROFILE
                for m in ((MIDDLE,) if p == "wide_cnn2" else (RANDOM, EARLY, MIDDLE)) for c in cases}
    require(set(keys) == expected and len(keys) == 13200, "Old references contain missing or extra combinations")
    return found


def preflight_manifest():
    hashes = {}
    protocol = read_json(PROTOCOL)
    old, wide = older_evidence(hashes, protocol)
    models, prior_models = terminal_models(hashes, old, wide)
    cases = cases_for_pool()
    references = reference_episodes(hashes, cases, prior_models)
    # One fixed key per model and map/budget combination, no model selection.
    episodes = [{"profile": item["profile"], "case": i, "episode_id": episode_name(
        item["profile"], FINAL, c["seed"], c["budget_pct"], c["map_id"])}
        for item in models for i, c in enumerate(cases) if item["seed"] == c["seed"]]
    require(len(episodes) == len(index(episodes, ("profile", "episode_id"))) == 5280, "Expected 5,280 new cases")
    return {"schema": 1, "device": "cpu", "torch_threads": 2, "version_info": versions(),
            "protocol": relative(PROTOCOL), "pool": relative(POOL), "pool_sha256": hashes[relative(POOL)],
            "source_sha256": hashes, "evaluation_code_sha256": {name: sha(HERE / name)
                    for name in ("provenance.py", "evaluate.py")},
            "sampling": SAMPLER, "cases": cases, "new_models": models, "reference_models": prior_models,
            "new_episodes": episodes, "expected_new_episodes": 5280, "reference_episodes": references,
            "expected_reference_episodes": 13200, "selected_steps": [EARLY, MIDDLE, FINAL],
            "wide_cnn2_at_10m": None, "wide_cnn2_random_reference": "wide_fullyconv2",
            "extension_decided_after_20m_results": True, "pool_already_viewed": True,
            "preflight_scope": "Source and case identities checked. Rehash and replay each earlier trace before merging."}


def verify_inputs(manifest):
    require(versions() == manifest["version_info"], "Evaluation interpreter or libraries changed")
    for name, digest in manifest["evaluation_code_sha256"].items():
        check_sha(HERE / name, digest)
    for name, digest in manifest["source_sha256"].items():
        check_sha(PROJECT / name, digest)

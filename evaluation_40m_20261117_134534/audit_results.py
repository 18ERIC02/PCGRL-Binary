"""Independent action replay and checkpoint/model evidence audit."""
from bisect import bisect_right
from collections import Counter
import platform
import sys
import traceback

import numpy as np

from provenance import (HERE, PROJECT, SOURCE, EARLIER_AUDIT, LEGACY, WIDE_EVAL, FINAL, PROFILE, SEEDS, BUDGETS,
                        load_pool, read_json, read_csv, sha, check_sha, index, require, episode_name, verify_inputs)
from audit_pcgrl import Checks, audit_episode, array_hash, board_of, pool_checks, write_csv, write_json
from evaluate import committed, imports, checked_model, utc
from replay_core import observation_of, occupancy_frames


def verify_bfs_oracle(maps, oracle_jobs, checks):
    freeze = read_json(EARLIER_AUDIT / "HASH_GOI_BAO_CAO.json")["sha256"]
    check_sha(EARLIER_AUDIT / "crosscheck_diameter.py", freeze["crosscheck_diameter.py"])
    from crosscheck_diameter import stats

    distinct = {}

    def compare(board, expected, label):
        key = board_of(board)
        if key not in distinct:
            distinct[key] = stats(board)
        checks.equal(distinct[key], expected, "floyd_warshall_crosscheck", label)

    from audit_pcgrl import exact_diameter, upstream_stats
    for group, group_maps in enumerate(maps):
        for map_id, board in enumerate(group_maps):
            compare(board, (upstream_stats(board_of(board))[0], exact_diameter(board_of(board))), f"pool/{group}/{map_id}")
    for row in oracle_jobs:
        with np.load(PROJECT / row["trace_path"], allow_pickle=False) as trace:
            for side in ("initial", "final"):
                compare(trace[side], (row[f"{side}_regions"], row[f"{side}_exact"]), f"{row['episode_key']}/{side}")
    return len(distinct)


def policy_spot_checks(manifest, checks):
    """Direct model forward on first/middle/last saved frame at a fixed key."""
    imports()
    from evaluate import legacy
    from pcgrl_checkpoint import digest
    probes = []
    for item in manifest["new_models"]:
        p, seed = item["profile"], item["seed"]
        name = episode_name(p, FINAL, seed, 20, 0)
        folder = HERE / "episodes" / p / name
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            frames = occupancy_frames(trace["initial"], trace["actions"], trace["cursors_xy"], item["rep"])
            actions, cursors, final = trace["actions"], trace["cursors_xy"], trace["final"]
        require(np.array_equal(frames[-1], final), f"Probe frame reconstruction failed: {p}/{name}")
        with np.load(folder / "sampling.npz", allow_pickle=False) as sampler:
            u, lo, hi = sampler["uniform"], sampler["cdf_lower"], sampler["cdf_upper"]
        model, _, adam = checked_model(item)
        for i in sorted({0, len(actions) // 2, len(actions) - 1}):
            obs = observation_of(p, frames[i], cursors[i])
            with legacy.torch.inference_mode():
                tensor, _ = model.policy.obs_to_tensor(obs)
                probs = model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy().astype(np.float64)
            probs /= probs.sum()
            cdf = np.cumsum(probs)
            cdf[-1] = 1.0
            action = bisect_right(cdf.tolist(), u[i])
            label = f"{p}/{name}/action_{i}"
            checks.equal(action, int(actions[i]), "uncached_policy_spot_action", label)
            # Check exact float64 witness bounds, including the first and last bins.
            checks.check(lo[i] == (cdf[action - 1] if action else 0.0) and hi[i] == cdf[action],
                         "uncached_policy_spot_cdf", label)
            probes.append({"profile": p, "seed": seed, "budget_pct": 20, "map_id": 0, "action_index": i,
                           "stored_action": int(actions[i]), "computed_action": action,
                           "cdf_bounds_exact": bool(lo[i] == (cdf[action - 1] if action else 0.0) and hi[i] == cdf[action])})
        checks.check(digest(model.policy.state_dict()) == item["signatures"]["weights"]
                     and digest(model.policy.optimizer.state_dict()) == adam, "probe_state_unchanged", f"{p}/{seed}")
        print(f"Verified policy spot checks {p} seed={seed}", flush=True)
    return probes


def read_reference_rows():
    original = index(read_csv(LEGACY / "episodes.csv"), ("episode_id",))
    wide = []
    for row in read_csv(WIDE_EVAL / "episodes_recomputed.csv"):
        if row["architecture"] == "cnn2":
            wide.append({key: value for key, value in row.items() if key != "architecture"})
    return {LEGACY: original, WIDE_EVAL: index(wide, ("episode_id",))}


def inspect_sampler(path, row, n_actions, checks, label):
    with np.load(path / "sampling.npz", allow_pickle=False) as archive:
        checks.equal(sorted(archive.files), ["cdf_lower", "cdf_upper", "uniform"], "cdf_fields", label)
        u, lo, hi = (archive[key] for key in ("uniform", "cdf_lower", "cdf_upper"))
    with np.load(path / "trace.npz", allow_pickle=False) as trace:
        a = trace["actions"]
    checks.check(u.shape == lo.shape == hi.shape == (row["steps"],)
                 and all(v.dtype == np.float64 and np.isfinite(v).all() for v in (u, lo, hi)), "cdf_arrays", label)
    uniforms = np.random.default_rng(row["action_seed"]).random(196 * 196)[:row["steps"]]
    checks.check(np.array_equal(u, uniforms), "cdf_seed_reconstructed", label)
    checks.check(((0 <= lo) & (lo <= u) & (u < hi) & (hi <= 1 + 1e-12)).all()
                 and (lo[a == 0] == 0).all() and (hi[a == n_actions - 1] == 1).all(),
                 "cdf_inverse_interval", label)
    return (u, lo, hi)


def perform():
    manifest = read_json(HERE / "manifest.json")
    verify_inputs(manifest)
    manifest_sha = sha(HERE / "manifest.json")
    pre, smoke, status = (read_json(HERE / name) for name in ("preflight.json", "smoke.json", "evaluation_status.json"))
    require(all(doc["manifest_sha256"] == manifest_sha for doc in (pre, smoke, status))
            and smoke["status"] == pre["status"] == "PASS" and status["status"] == "COMPLETE"
            and status["completed"] == status["expected"] == 5280, "Preflight, smoke, or evaluation status differs")
    model_index = index([*manifest["new_models"], *manifest["reference_models"]], ("profile", "seed", "step"))
    smoke_index = index(smoke["models"], ("profile", "seed"))
    weight_index = index(status["weight_checks"], ("profile", "seed"))
    require(len(smoke_index) == len(weight_index) == 12, "Incomplete inference hash evidence")
    for key, evidence in weight_index.items():
        require(evidence["weights_and_adam_unchanged"] and smoke_index[key]["status"] == "PASS"
                and evidence["weights_sha256"] == smoke_index[key]["weights_sha256"]
                and evidence["adam_signature"] == smoke_index[key]["adam_signature"], f"Model state check differs: {key}")
    new_job_rows = []
    for job in manifest["new_episodes"]:
        case = manifest["cases"][job["case"]]
        new_job_rows.append({**case, **job, "step": FINAL})
    old_job_rows = manifest["reference_episodes"]
    jobs = index(new_job_rows + old_job_rows, ("profile", "step", "seed", "budget_pct", "map_id"))
    require(len(jobs) == 18480, f"Wrong audit episode count: {len(jobs)}")
    expected_folders = {(j["profile"], j["episode_id"]) for j in new_job_rows}
    observed_folders = {(profile.name, path.name) for profile in (HERE / "episodes").iterdir()
                        for path in profile.iterdir()}
    require({p.name for p in (HERE / "episodes").iterdir()} == set(PROFILE)
            and expected_folders == observed_folders, "Missing, extra, or repeated committed directory keys")
    checks = Checks()
    maps, cursors = load_pool()
    sys.path.insert(0, str(SOURCE))
    from ported import helper
    pool_checks(PROJECT, maps, cursors, helper, checks)
    expected_cases = index(manifest["cases"], ("seed", "budget_pct", "map_id"))
    reference_rows = read_reference_rows()
    old_prefix = previous_map = previous_cdf = None
    endpoints = {}
    rows = []
    digest_rows = []
    counts = Counter()
    steps = Counter()
    flips = Counter()
    for p, step, seed, budget, map_id in sorted(jobs, key=lambda key: (key[0], key[1], key[2], key[4], key[3])):
        group_key = p, step, seed, map_id
        if group_key != previous_map:
            old_prefix = previous_cdf = None
            previous_map = group_key
        job = jobs[p, step, seed, budget, map_id]
        case = expected_cases[seed, budget, map_id]
        rep = PROFILE[p]["rep"]
        eid = episode_name(p, step, seed, budget, map_id)
        require(eid == job["episode_id"], f"Wrong episode ID: {job}")
        label = f"{p}/{eid}"
        item = model_index[p, seed, step] if step else {"model_sha": "none"}
        if step == FINAL:
            folder, marker, _ = committed(HERE, job, case, item, manifest_sha)
            original = None
            result_sha = marker["files"]["result.json"]
        else:
            root = PROJECT / job["root"]
            folder = root / "episodes" / eid
            require({path.name for path in folder.iterdir()} == {"before_after.png", "result.json", "trace.npz"},
                    f"Earlier result is not committed: {folder}")
            result_sha = check_sha(folder / "result.json", job["result_sha256"])
            original = reference_rows[root][eid,]
        before_issues = len(checks.issues)
        key = (f"ppo_{step}" if step else "random", rep, seed, budget, map_id)
        row, old_prefix, trace_sha = audit_episode(folder, key, maps, cursors, {(rep, seed, step): item["model_sha"]},
                                                   original, old_prefix, checks, helper, endpoints)
        require(row is not None, f"Unreadable episode trace: {label}")
        for name in ("budget", "max_changes", "max_iterations", "initial_map_sha", "action_seed", "trajectory_seed"):
            checks.equal(row[name], case[name], "paired_design_field", f"{label}/{name}")
        if step == FINAL:
            cdf = inspect_sampler(folder, row, PROFILE[p]["actions"], checks, label)
            if previous_cdf is not None:
                n = min(len(cdf[0]), len(previous_cdf[0]))
                checks.check(all(np.array_equal(a[:n], b[:n]) for a, b in zip(cdf, previous_cdf)),
                             "cdf_budget_prefix", label)
            previous_cdf = cdf
        else:
            checks.equal(trace_sha, job["trace_sha256"], "earlier_trace_sha256", label)
        for issue in checks.issues[before_issues:]:
            issue["profile"] = p
            issue["milestone"] = step
        origin = (folder / "trace.npz").relative_to(PROJECT).as_posix()
        stop_reasons = [name for name, flag in (("goal", "goal_reached"), ("edit_cap", "edit_cap_reached"),
                        ("iteration_cap", "iteration_cap_reached")) if row[flag]]
        rows.append({"profile": p, "budget_pct": budget, "episode_key": label, "trace_path": origin,
                     "stop_reasons": "+".join(stop_reasons), **row})
        digest_rows.append({"episode_key": label, "trace_path": origin, "trace_sha256": trace_sha,
                            "result_sha256": result_sha, "sampling_sha256": marker["files"]["sampling.npz"] if step == FINAL else "",
                            "before_after_png_sha256": marker["files"]["before_after.png"] if step == FINAL else "",
                            "commit_sha256": sha(folder / "COMMITTED.json") if step == FINAL else ""})
        category = "random" if step == 0 else str(step)
        counts[category] += 1
        steps[category] += row["steps"]
        flips[category] += bool(row["success"] != row["exact_success"])
        if len(rows) % 1320 == 0:
            print(f"AUDIT {len(rows)}/18480, discrepancies={len(checks.issues)}", flush=True)
    checks.equal(dict(counts), {"random": 3960, "10240000": 3960, "20480000": 5280, "40960000": 5280}, "episode_counts", "all")
    checks.equal(len({row["episode_key"] for row in rows}), 18480, "unique_case_keys", "all")
    disagreements = [r for r in rows if r["success"] != r["exact_success"]]
    floyd_maps = verify_bfs_oracle(maps, disagreements, checks)
    if not checks.issues:
        probes = policy_spot_checks(manifest, checks)
    else:
        probes = []
    verify_inputs(manifest)
    leftovers = sorted(p.name for p in (HERE / "pending").glob("*"))
    write_csv(HERE / "episodes_recomputed.csv", rows)
    write_csv(HERE / "episode_hashes.csv", digest_rows)
    write_csv(HERE / "metric_disagreements.csv", disagreements)
    write_csv(HERE / "policy_spot_checks.csv", probes)
    audit = {
        "status": "FAIL" if checks.issues else "PASS", "utc": utc(), "manifest_sha256": manifest_sha,
        "episode_counts": dict(counts), "actions_replayed": dict(steps), "label_changes": dict(flips),
        "incomplete_staging_ignored": leftovers, "checks": dict(checks.counts), "issues": checks.issues,
        "recomputed_csv_sha256": sha(HERE / "episodes_recomputed.csv"),
        "episode_hash_catalog_sha256": sha(HERE / "episode_hashes.csv"),
        "new_sampler_action_intervals_checked": steps[str(FINAL)], "uncached_policy_action_spot_checks": len(probes),
        "floyd_warshall_distinct_maps_checked": floyd_maps, "runtime": platform.platform(),
        "scope": [
            "All new and referenced traces: initial map, actions, cursor chronology, reconstructed final map, per-step reward, effective edits, stopping, upstream and exact BFS measures.",
            "All new action-seed uniform draws and winning inverse-CDF intervals checked. Independent uncached forwards for first/middle/last actions where distinct at the fixed 20% map 0 for each model.",
            "Full logits and non-winning CDF bins are not logged. The audit does not independently regenerate every PPO probability. Earlier PPO traces contain no CDF intervals.",
            "Checkpoint bytes/checksums, code and run metadata validated; runtime.pkl not executed. Wall times are metadata.",
            "Exact BFS labels refer to the same terminal states produced under upstream stopping.",
        ],
    }
    write_json(HERE / "audit.json", audit)
    print(audit["status"], dict(counts), dict(steps), flush=True)
    return int(bool(checks.issues))


if __name__ == "__main__":
    try:
        sys.exit(perform())
    except Exception as error:
        write_json(HERE / "audit.json", {"status": "FAIL", "utc": utc(), "error": repr(error), "traceback": traceback.format_exc()})
        raise

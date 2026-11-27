"""Run the bounded Windows worker, evaluator parity, replay, and timing checks."""
from collections import defaultdict, deque
from dataclasses import replace
import os
from pathlib import Path
import platform
from queue import Empty
import sys
import time

import numpy as np

from .catalog import CELLS, EVALUATION, GROUPS, HERE, MILESTONES, PROFILES, PROJECT, SIZE, Catalog, read_csv, read_json, require, verify_sha
from .engine import Setup
from .geometry import NEIGHBORS, exact_geometry
from .records import ReplayLibrary, unique, write_json
from .worker import WorkerClient


def exchange(client, command, arguments=None, *, timeout=30, accept_error=False):
    started = time.perf_counter_ns()
    request_id = client.send(command, arguments)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            rid, kind, result = client.replies.get(timeout=.3)
        except Empty:
            require(client.process.is_alive(), f"Worker exited during {command}")
            continue
        require(rid == request_id, "Unexpected response sequence")
        if kind == "progress":
            print(result, flush=True)
            continue
        if kind == "error" and not accept_error:
            raise RuntimeError(result["traceback"])
        require(kind == ("error" if accept_error else "result"), "Wrong worker result kind")
        return result, (time.perf_counter_ns() - started) / 1e6
    raise TimeoutError(f"Worker timed out: {command}")


def latency(values):
    return {"samples": len(values), "p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)),
            "max_ms": float(max(values))}


def shortest_distance(board, first, last):
    x, y = first
    ex, ey = last
    start, end = y * SIZE + x, ey * SIZE + ex
    pending = deque([(start, 0)])
    visited = {start}
    while pending:
        cell, distance = pending.popleft()
        if cell == end:
            return distance
        for neighbor in NEIGHBORS[cell]:
            if neighbor not in visited and not board.flat[neighbor]:
                visited.add(neighbor)
                pending.append((neighbor, distance + 1))
    raise RuntimeError("False diameter path")


def check_geometry(board, stats):
    geometry = exact_geometry(board.tobytes())
    require((geometry.regions, geometry.diameter) == stats(board), "BFS disagrees with Floyd–Warshall")
    path = geometry.path_xy
    if path:
        require(len(path) == geometry.diameter + 1 and all(board[y, x] == 0 for x, y in path)
                and all(abs(x1-x2) + abs(y1-y2) == 1 for (x1, y1), (x2, y2) in zip(path, path[1:]))
                and shortest_distance(board, path[0], path[-1]) == geometry.diameter,
                "Highlighted path does not realize the diameter")
    else:
        require(board.all() and geometry.diameter == 0 and geometry.regions == 0, "Nonempty graph has no path")
    return geometry


def test_replay(catalog, library):
    audit_folder = PROJECT / "analysis_results_20261113_135458"
    sys.path.insert(0, str(audit_folder))
    for name in ("audit_pcgrl.py", "crosscheck_diameter.py"):
        verify_sha(audit_folder / name, catalog.bundle[f"source_evidence/{audit_folder.name}/{name}"])
    from crosscheck_diameter import stats
    from audit_pcgrl import board_of, upstream_stats
    hashes = {r["episode_key"]: r for r in read_csv(catalog.evidence("episode_hashes.csv"))}
    seen = {}
    checked = []
    for group in GROUPS:
        traces = library.group(group)
        for profile, trace in traces.items():
            m, a = trace.metadata, trace.arrays
            row = hashes[m["episode_key"]]
            source = PROJECT / row["trace_path"]
            require(row["trace_sha256"] == m["episode_trace_sha256"], "Replay source hash differs")
            verify_sha(source, row["trace_sha256"])
            verify_sha(source.with_name("COMMITTED.json"), row["commit_sha256"])
            verify_sha(source.with_name("result.json"), row["result_sha256"])
            with np.load(source, allow_pickle=False) as original:
                require(all(np.array_equal(a[key], original[key]) for key in ("initial", "final", "actions", "rewards"))
                        and np.array_equal(a["cursors_xy"][:-1], original["cursors_xy"]), "Replay differs from audit trace")
            original_result = read_json(source.with_name("result.json"))
            end = trace.frame(trace.steps)
            checks = {"success": int(end.upstream_goal), "exact_success": int(end.bfs_goal), "steps": end.step,
                      "successful_edits": end.edits, "reward_sum": end.total_reward, "initial_path": int(a["path_upstream"][0]),
                      "final_path": end.upstream, "final_exact": end.diameter, "final_regions": end.regions}
            require(all(original_result[k] == v for k, v in checks.items())
                    and trace.frame(trace.steps + 500).step == trace.steps, "Replay terminal metrics or frame clamp differ")
            for t, board in enumerate(a["maps"]):
                key = board.tobytes()
                if key not in seen:
                    g = check_geometry(board, stats)
                    seen[key] = (g.regions, g.diameter, upstream_stats(board_of(board))[1])
                require(seen[key] == (a["regions"][t], a["diameter_bfs"][t], a["path_upstream"][t]), "Replay frame metric differs")
                if t:
                    frame = trace.frame(t)
                    rep, action = PROFILES[profile][1], frame.action
                    expected = a["maps"][t-1].copy()
                    if frame.target is not None:
                        x, y = frame.target
                        tile = action % 2 if rep == "wide" else action - (1 if rep == "narrow" else 4)
                        expected[y, x] = tile
                    require(np.array_equal(expected, board), "Invented or missing map transition in replay")
            checked.append({"group": group, "profile": profile, **checks})
    for synthetic in (np.zeros((SIZE, SIZE), dtype=np.uint8), np.ones((SIZE, SIZE), dtype=np.uint8),
                      np.tile([0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1], (SIZE, 1)).astype(np.uint8)):
        check_geometry(synthetic, stats)
    return {"traces": checked, "distinct_replay_boards": len(seen), "edge_boards": 3}


def test_missing(catalog):
    key = ("narrow_cnn2", 42, MILESTONES[-1])
    old = catalog.models[key]
    catalog.models[key] = {**old, "path": f"pcgrl_demo/validation/missing_{unique()}"}
    try:
        catalog.verified_checkpoint(key)
    except FileNotFoundError as error:
        require(Path(error.filename).name == "COMMITTED.json", "Wrong missing-file failure")
    else:
        raise RuntimeError("Missing checkpoint silently accepted")
    finally:
        catalog.models[key] = old
    replay = ReplayLibrary(catalog)
    row = replay.rows["mixed", "narrow_cnn2"]
    name = f"_qa_missing_{unique()}.npz"
    catalog.bundle[f"demo/{name}"] = row["replay_sha256"]
    row["trace"] = name
    try:
        replay.group("mixed")
    except FileNotFoundError as error:
        require(Path(error.filename).name == name, "Wrong replay missing-file failure")
    else:
        raise RuntimeError("Missing replay silently accepted")
    finally:
        del catalog.bundle[f"demo/{name}"]


def run_episode(client, start, *, pause_after=None):
    info = start
    times = defaultdict(list)
    all_active, round_trips = [], []
    while not info["ended"]:
        info, round_trip = exchange(client, "advance")
        if len(info["times"]) == 4:
            all_active.append(info["worker_ms"])
            round_trips.append(round_trip)
        for profile, measurements in info["times"].items():
            times[profile].append(measurements)
        if info["tick"] == pause_after:
            time.sleep(.23)
            idle, _ = exchange(client, "describe")
            require(idle["tick"] == pause_after, "Worker advanced while paused")
    return Path(info["saved"]), times, all_active, round_trips


def verify_live_snapshot(folder, references):
    commit = read_json(folder / "COMMITTED.json")
    compared = []
    for profile, trace in references.items():
        metadata = commit["results"][profile]
        expected = trace.metadata
        for key in ("steps", "successful_edits", "success", "exact_success", "stop_reasons", "initial_map_sha", "final_map_sha",
                    "max_changes", "max_iterations", "budget_pct"):
            require(metadata[key] == expected[key], f"Live outcome differs: {profile}/{key}")
        require(metadata["action_seed"] == int(expected["action_seed"]) and metadata["trajectory_seed"] == int(expected["trajectory_seed"])
                and metadata["checkpoint_sha256"] == expected["checkpoint_sha"], f"Live model or RNG differs: {profile}")
        path = folder / f"{profile}.npz"
        verify_sha(path, metadata["trace_sha256"])
        verify_sha(folder / f"{profile}_before_after.png", metadata["png_sha256"])
        with np.load(path, allow_pickle=False) as live:
            require(all(np.array_equal(live[name], array) for name, array in trace.arrays.items()),
                    f"Live frames, actions, rewards, cursor or termination differ: {profile}")
            n = trace.steps
            rng = np.random.default_rng(int(expected["action_seed"]))
            require(np.array_equal(live["uniforms"], rng.random(CELLS**2)[:n]), f"Live uniform prefix differs: {profile}")
        compared.append({"profile": profile, "steps": trace.steps, "edits": metadata["successful_edits"],
                         "reward": metadata["reward_sum"], "stop_reasons": metadata["stop_reasons"], "status": "PASS"})
    return compared


def test_worker(catalog, replay, output):
    client = WorkerClient(output)
    try:
        setup = Setup()
        start, startup_ms = exchange(client, "prepare", setup, timeout=90)
        require(len(start["frames"]) == 4 and start["frames"][0].cursor == start["frames"][1].cursor
                and all(np.array_equal(f.board, start["initial"]) and f.step == 0 for f in start["frames"]), "Unequal reset")
        before, _ = exchange(client, "describe")
        continuous, times, batch, rtt = run_episode(client, start)
        matched = verify_live_snapshot(continuous, replay)
        after, _ = exchange(client, "describe")
        require(before["current_signatures"] == after["current_signatures"] and before["cache_size"] == after["cache_size"] == 4,
                "Weights or Adam changed during inference")
        print(f"LIVE PASS {[(r['profile'], r['steps']) for r in matched]}", flush=True)

        reused, warm_reset_ms = exchange(client, "prepare", setup)
        require(all(m["cache_hit"] for m in reused["models"].values()), "Reset reloaded weights")
        paused, *_ = run_episode(client, reused, pause_after=8)
        verify_live_snapshot(paused, replay)
        with_safe_pause, _ = exchange(client, "describe")
        require(with_safe_pause["current_signatures"] == before["current_signatures"], "Paused weights changed")
        print("PAUSE/CONTINUE PASS exact trace on all four configurations", flush=True)

        new_setup = replace(setup, profiles=("narrow_cnn2",), checkpoint_step=MILESTONES[0],
                            model_seed=1042, source="new_seed", map_seed=2020000, budget_pct=0, action_seed=18)
        alternate, _ = exchange(client, "prepare", new_setup)
        init = alternate["map_init"]
        fixed_second, _, fixed_meta = catalog.fixed_map(42, 1, 0)
        require(init["reset_attempt"] == 2 and init["empty_probability"] == fixed_meta["empty_probability"] != .5
                and np.array_equal(alternate["initial"], fixed_second) and init["action_seed"] == 18
                and alternate["frames"][0].max_changes == 1 and alternate["frames"][0].max_iterations == CELLS
                and not alternate["models"]["narrow_cnn2"]["cache_hit"], "New seeded map, 0% cap, or model switch differs")
        one_action, _ = exchange(client, "advance")
        require(one_action["tick"] == 1, "Single model didn't step")
        reset, _ = exchange(client, "prepare", new_setup)
        require(reset["tick"] == 0 and reset["map_init"] == init and np.array_equal(reset["initial"], alternate["initial"])
                and reset["models"]["narrow_cnn2"]["cache_hit"], "Mid-episode reset did not reproduce inputs")
        same_action, _ = exchange(client, "advance")
        require(same_action["frames"][0].action == one_action["frames"][0].action, "Reset changed the first sampled action")
        invalid, _ = exchange(client, "prepare", replace(setup, budget_pct=13), accept_error=True)
        require("ngân sách" in invalid["message"] and client.process.is_alive(), "Invalid setup was not reported safely")
        again, _ = exchange(client, "prepare", setup)
        require(all(m["cache_hit"] for m in again["models"].values()), "Switching back reloaded a verified checkpoint")
        peak, _ = exchange(client, "describe")
        frame, _ = exchange(client, "advance")
        require(frame["tick"] == 1, "Worker did not recover after invalid configuration")
    finally:
        closed = client.close(timeout=8)
    require(closed["exitcode"] == 0 and not closed["forced"], "Worker required forced cleanup")
    require(any(p.is_dir() for p in Path(again["session"]).glob("frame_00001_*")), "Active partial episode not saved on shutdown")
    print("RESET, MODEL SWITCH, 0%, CLOSE PASS", flush=True)
    components = ("policy_sampling", "env_step", "BFS_and_trace")
    timing = {p: {label: latency([x[i] for x in values]) for i, label in enumerate(components)} for p, values in times.items()}
    return {"compared_to_evaluator": matched, "pause_after_8_exact": True, "policy_and_adam_unchanged": True,
            "test_snapshot": str(continuous), "pause_snapshot": str(paused), "case": "seed 42/map 00/20%/40,96 triệu",
            "startup_round_trip_ms": startup_ms, "warm_reset_round_trip_ms": warm_reset_ms,
            "cold_load_ms_by_model": {p: m["load_ms"] for p, m in start["models"].items()},
            "latency_by_profile": timing, "four_active_worker": latency(batch), "four_active_ipc_round_trip": latency(rtt),
            "working_set_after_four": after["memory"], "working_set_after_switch": peak["memory"],
            "first_loaded_memory": before["memory"], "system": peak["system"], "device": start["device"],
            "new_seeded_map": init, "shutdown": closed, "reset_while_active": True, "model_switch_20m_1042": True}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    output = HERE / "validation"
    output.mkdir(exist_ok=True)
    root = output / f"run_{unique()}"
    root.mkdir()
    c = Catalog()
    c.check_runtime()
    for key in c.models:
        c.verified_checkpoint(key)
    print("CHECKPOINT HASH PASS 24/24", flush=True)
    test_missing(c)
    library = ReplayLibrary(c)
    replay = test_replay(c, library)
    print(f"REPLAY PASS {len(replay['traces'])} traces / {replay['distinct_replay_boards']} distinct frames", flush=True)
    worker = test_worker(c, library.group("mixed"), root)
    # Read the same OS counters as the project's Windows benchmarks.
    sys.path.insert(0, str(PROJECT / "hardware_benchmark"))
    from resources import memory
    report = {"status": "PASS", "manifest_sha256": c.manifest_sha, "verified_checkpoint_files": len(c.models),
              "missing_checkpoint_rejected": True, "missing_replay_rejected": True, "replay": replay, "worker": worker,
              "host": {"platform": platform.platform(), "logical_cpus": os.cpu_count(), "driver_memory": memory(os.getpid())},
              "scope": "Backend, Windows spawn, and replay checks. Tk GUI observations are reported separately."}
    for key in c.models:
        c.verified_checkpoint(key)
    write_json(root / "validation.json", report)
    print(f"PASS {root / 'validation.json'}", flush=True)


if __name__ == "__main__":
    main()

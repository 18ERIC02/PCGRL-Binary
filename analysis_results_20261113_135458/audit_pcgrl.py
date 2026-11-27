"""Read-only audit of stored trajectories. No model loading, env.step, or evaluator import."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import sys
import time
import zipfile

import numpy as np

sys.dont_write_bytecode = True
REPS = ("narrow", "turtle", "wide")
SEEDS = (42, 1042, 2042)
AGENTS = ("ppo_10240000", "ppo_20480000", "random")
BUDGETS = range(0, 101, 10)
ACTION_COUNTS = dict(zip(REPS, (3, 6, 392)))
SIZE = 14
CELLS = SIZE ** 2
BITS = tuple(1 << i for i in range(CELLS))
ALL = (1 << CELLS) - 1
NOT_LEFT = ALL ^ sum(BITS[::SIZE])
NOT_RIGHT = ALL ^ sum(BITS[SIZE - 1::SIZE])
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def episode_id(agent, rep, seed, budget, map_id):
    return f"{agent}_{rep}_{seed}_b{budget:03d}_m{map_id:02d}"


def board_of(array):
    return int.from_bytes(np.packbits((array == 0).ravel(), bitorder="little").tobytes(), "little")


def sweep(board, source):
    """Breadth-first distance layers represented as integer bit sets."""
    frontier = visited = source
    distance = 0
    while True:
        neighbors = ((frontier & NOT_LEFT) >> 1) | ((frontier & NOT_RIGHT) << 1)
        neighbors |= (frontier >> SIZE) | (frontier << SIZE)
        new = neighbors & board & ~visited
        if not new:
            return distance, frontier, visited
        visited |= new
        frontier = new
        distance += 1


@lru_cache(maxsize=200_000)
def upstream_stats(board):
    """Independent implementation of pinned double sweep, with row-major argmax ties."""
    remaining = board
    regions = path = 0
    while remaining:
        _, farthest, component = sweep(board, remaining & -remaining)
        distance, _, _ = sweep(board, farthest & -farthest)
        path = max(path, distance)
        remaining ^= component
        regions += 1
    return regions, path


@lru_cache(maxsize=None)
def exact_diameter(board):
    """Max finite shortest-path distance, scanning every empty cell as source."""
    remaining = board
    diameter = 0
    while remaining:
        source = remaining & -remaining
        diameter = max(diameter, sweep(board, source)[0])
        remaining ^= source
    return diameter


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.issues = []

    def check(self, condition, category, item, detail=None):
        self.counts[category] += 1
        if not condition:
            self.issues.append(dict(category=category, item=str(item), detail=detail))
        return condition

    def equal(self, actual, expected, category, item):
        if isinstance(expected, float):
            try:
                same = math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
            except (ValueError, TypeError):
                same = False
        else:
            same = actual == expected
        self.check(same, category, item, {"actual": actual, "expected": expected} if not same else None)


def verify_sources(project, evaluation, checks, input_hashes):
    source = project / "reproduction_binary"
    evaluator = project / "pcgrl_evaluation_v1"

    def read_hashed(path):
        input_hashes[str(path.relative_to(project))] = sha(path)
        return read_json(path)

    manifest = read_hashed(evaluation / "manifest.json")
    status = read_hashed(evaluation / "evaluation_status.json")
    preflight = read_hashed(evaluation / "preflight.json")
    smoke = read_hashed(evaluation / "smoke.json")
    protocol = read_hashed(source / "protocol_lock/locked_protocol.json")
    hashes = manifest["source_hashes"]
    checks.equal(hashes, read_hashed(evaluator / "source_hashes.json"), "source_manifest", "source_hashes.json")
    for relative, expected in hashes.items():
        path = source / relative
        digest = sha(path)
        input_hashes[str(path.relative_to(project))] = digest
        checks.equal(digest, expected, "source_hash", relative)
    for relative, expected in read_hashed(evaluator / "PACKAGE_SHA256.json").items():
        path = evaluator / relative
        digest = sha(path)
        input_hashes[str(path.relative_to(project))] = digest
        checks.equal(digest, expected, "evaluator_package_hash", relative)
    checks.equal(sha(evaluator / "evaluate_pcgrl.py"), manifest["script_sha"], "evaluator_hash", "evaluate_pcgrl.py")
    checks.equal(status["completed"], 11880, "status", "completed")
    checks.equal(status["expected"], 11880, "status", "expected")
    checks.equal(status["complete"], True, "status", "complete")
    checks.equal(preflight["status"], "PASS", "preflight", "status")
    checks.equal(preflight["checkpoints"], manifest["checkpoints"], "preflight", "checkpoints")
    checks.equal(preflight["source_hashes"], hashes, "preflight", "source_hashes")
    checks.equal(smoke["manifest"], manifest, "smoke", "manifest")
    checks.equal(smoke["status"], "PASS", "smoke", "status")
    checks.equal(protocol["evaluation"]["map_pool_sha256"], hashes["protocol_lock/final_evaluation_inputs.npz"], "protocol", "pool_sha")
    checks.equal(manifest["seeds"], list(SEEDS), "protocol", "seeds")
    checks.equal(manifest["budgets"], [b / 100 for b in BUDGETS], "protocol", "manifest budgets")
    checks.equal(protocol["evaluation"]["budgets"], manifest["budgets"], "protocol", "locked budgets")
    checks.equal(manifest["maps_per_run"], 40, "protocol", "maps_per_run")
    checks.equal(protocol["evaluation"]["maps_per_model"], 40, "protocol", "locked maps_per_model")
    expected_checkpoints = set(itertools.product(REPS, SEEDS, (10240000, 20480000)))
    for label, items in (("manifest", manifest["checkpoints"]), ("smoke", smoke["results"])):
        counts = Counter((row["rep"], row["seed"], row["step"]) for row in items)
        checks.equal(counts, Counter(expected_checkpoints), "checkpoint_keys", label) if counts == Counter(expected_checkpoints) else checks.check(False, "checkpoint_keys", label, repr(counts))
    for row in smoke["results"]:
        checks.check(row["repeatability"] == "PASS" and row["weights_unchanged"], "smoke", str((row["rep"], row["seed"], row["step"])))

    checkpoints = {}
    campaign = project / "main_training_extend_20m/campaigns/binary_20m_continuation"
    folders = {}
    for row in manifest["checkpoints"]:
        key = row["rep"], row["seed"], row["step"]
        label = str(key)
        run = campaign / f"{row['rep']}_seed_{row['seed']}"
        folder = run / "checkpoints" / PureWindowsPath(row["path"]).name
        folders[key] = folder
        try:
            marker = read_hashed(folder / "COMMITTED.json")
            checks.equal(sha(folder / "COMMITTED.json"), row["marker_sha"], "checkpoint_marker", label)
            for name in ("model.zip", "runtime.pkl"):
                digest = sha(folder / name)
                input_hashes[str((folder / name).relative_to(project))] = digest
                checks.equal(digest, marker["files"][name], "checkpoint_bytes", f"{label}/{name}")
            checks.equal(marker["files"]["model.zip"], row["model_sha"], "checkpoint_model_sha", label)
            checks.equal(marker["reason"], "complete", "checkpoint_metadata", f"{label}/reason")
            checks.equal(marker["signatures"]["timesteps"], key[2], "checkpoint_metadata", f"{label}/timesteps")
            checks.equal(marker["fingerprint"]["versions"], row["training_versions"], "checkpoint_metadata", f"{label}/versions")
            checks.equal(row["training_versions"], manifest["versions"], "checkpoint_metadata", f"{label}/evaluation versions")
            recorded_source = {name.replace("\\", "/"): value for name, value in marker["fingerprint"]["files"].items()}
            for name, digest in hashes.items():
                if not name.endswith(".npz"):
                    checks.equal(recorded_source.get(f"reproduction_binary/{name}"), digest, "checkpoint_source", f"{label}/{name}")
            with zipfile.ZipFile(folder / "model.zip") as archive:
                data = json.loads(archive.read("data"))
            checks.equal(data["num_timesteps"], key[2], "checkpoint_zip_metadata", f"{label}/timesteps")
            checks.equal(data["seed"], key[1], "checkpoint_zip_metadata", f"{label}/seed")
            for name in ("n_envs", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm", "normalize_advantage", "target_kl", "use_sde", "learning_rate"):
                checks.equal(data.get(name), protocol["ppo"][name], "checkpoint_zip_metadata", f"{label}/{name}")
            for name, expected in (("representation", key[0]), ("cnn_variant", "snapshot")):
                checks.equal(data["policy_kwargs"][name], expected, "checkpoint_zip_metadata", f"{label}/{name}")
            checkpoints[key] = row["model_sha"]
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            checks.check(False, "checkpoint_unreadable", label, repr(error))
    for rep, seed in itertools.product(REPS, SEEDS):
        label = f"{rep}_{seed}"
        parent = folders.get((rep, seed, 10240000))
        child = folders.get((rep, seed, 20480000))
        if parent is None or child is None:
            continue
        try:
            adoption = read_hashed(parent / "EXTENSION_ADOPTION.json")
            checks.equal(adoption["original_committed_sha256"], sha(parent / "COMMITTED.json"), "continuation", label)
            matching = []
            for path in (child.parent.parent / "sessions").glob("*/initial_state.json"):
                state = read_hashed(path)
                origin = state.get("source_checkpoint")
                if origin and PureWindowsPath(origin).name == parent.name:
                    matching.append(state)
            checks.check(bool(matching), "continuation", label, "matching 10.24M source_checkpoint in extension sessions")
            old = read_json(parent / "COMMITTED.json")["signatures"]
            for state in matching:
                for field in ("weights", "optimizer", "rng", "environment", "trainer", "timesteps", "epochs", "optimizer_steps"):
                    checks.equal(state["signatures"].get(field), old[field], "continuation_state", f"{label}/{field}")
        except (OSError, KeyError, ValueError) as error:
            checks.check(False, "continuation", label, repr(error))
    return manifest, checkpoints


def index_csv(path, key_fields, expected, checks):
    rows = read_csv(path)
    keys = [tuple(row[field] for field in key_fields) for row in rows]
    counts = Counter(keys)
    for key, count in counts.items():
        if count > 1:
            checks.check(False, "duplicate_csv_key", path.name, {"key": key, "count": count})
    for key in sorted(expected - set(keys)):
        checks.check(False, "missing_csv_key", path.name, key)
    for key in sorted(set(keys) - expected):
        checks.check(False, "unexpected_csv_key", path.name, key)
    return dict(zip(keys, rows))


def csv_values(row, original, checks, category, label):
    if original is None:
        return
    checks.equal(sorted(row), sorted(original), f"{category}_columns", label)
    for name, expected in row.items():
        value = original.get(name)
        if isinstance(expected, (str, bool, int)):
            expected = str(expected)
        checks.equal(value, expected, category, f"{label}/{name}")


@lru_cache(maxsize=120)
def uniform_prefix(seed):
    return np.random.default_rng(seed).random(CELLS ** 2)


@lru_cache(maxsize=120)
def narrow_cursor_prefix(seed):
    rng = np.random.default_rng(seed)
    rng.choice([0, 1], size=(SIZE, SIZE), p=[.5, .5])
    rng.integers(SIZE)
    rng.integers(SIZE)
    return rng.integers(SIZE, size=(CELLS ** 2 - 1, 2))


def replay(rep, initial_board, initial_stats, actions, rewards, cursor_trace, cap, initial_cursor, checks, label):
    board = initial_board
    regions, path = initial_stats
    initial_path = path
    edits = 0
    ever_edited = 0
    x, y = map(int, initial_cursor)
    reward_errors = []
    early_stops = []
    cursor_errors = []
    for index, action in enumerate(actions.tolist()):
        new_value = None
        if rep == "wide":
            location, new_value = divmod(action, 2)
        else:
            if rep == "turtle" and (x != cursor_trace[index, 0] or y != cursor_trace[index, 1]):
                cursor_errors.append(index + 1)
            if rep == "narrow":
                x, y = map(int, cursor_trace[index])
                if action:
                    location, new_value = SIZE * y + x, action - 1
            elif action >= 4:
                location, new_value = SIZE * y + x, action - 4
            else:
                dx, dy = MOVES[action]
                x = min(max(x + dx, 0), SIZE - 1)
                y = min(max(y + dy, 0), SIZE - 1)
        expected_reward = 0
        if new_value is not None:
            tile = BITS[location]
            if bool(board & tile) == bool(new_value):
                board ^= tile
                ever_edited |= tile
                edits += 1
                old_regions, old_path = regions, path
                regions, path = upstream_stats(board)
                expected_reward = 5 * (abs(old_regions - 1) - abs(regions - 1)) + path - old_path
        if rewards[index] != expected_reward:
            reward_errors.append({"step": index + 1, "expected": expected_reward, "observed": float(rewards[index])})
        if index + 1 < len(actions) and ((regions == 1 and path - initial_path >= 20) or edits >= cap):
            early_stops.append(index + 1)
    checks.check(not reward_errors, "replay_step_reward", label, reward_errors)
    checks.check(not early_stops, "replay_no_early_stop", label, early_stops)
    if rep == "turtle":
        checks.check(not cursor_errors, "turtle_cursor_trajectory", label, cursor_errors)
    return board, edits, ever_edited.bit_count()


def audit_episode(folder, key, pool, cursors, checkpoints, original, previous, checks, helper, pinned_cache):
    agent, rep, seed, budget, map_id = key
    label = folder.name
    run_index = SEEDS.index(seed)
    result = read_json(folder / "result.json")
    digest = sha(folder / "trace.npz")
    checks.equal(digest, result.get("artifact_sha"), "trace_checksum", label)
    with np.load(folder / "trace.npz", allow_pickle=False) as archive:
        checks.equal(sorted(archive.files), ["actions", "cursors_xy", "final", "initial", "rewards"], "trace_schema", label)
        initial, final, actions, rewards, cursor_trace = (archive[name] for name in ("initial", "final", "actions", "rewards", "cursors_xy"))
    trace = actions, rewards, cursor_trace
    map_valid = all(array.shape == (SIZE, SIZE) and array.dtype == np.uint8 and np.isin(array, (0, 1)).all() for array in (initial, final))
    n = len(actions)
    trace_valid = (actions.shape == (n,) and actions.dtype == np.int16 and 0 < n <= CELLS ** 2
                   and rewards.shape == (n,) and rewards.dtype == np.float64 and np.isfinite(rewards).all()
                   and cursor_trace.shape == (n, 2) and cursor_trace.dtype == np.int16
                   and ((actions >= 0) & (actions < ACTION_COUNTS[rep])).all())
    if not checks.check(map_valid and trace_valid, "array_shape_dtype_range", label):
        return None, None, digest
    if rep != "wide" and not checks.check(((cursor_trace >= 0) & (cursor_trace < SIZE)).all(), "cursor_range", label):
        return None, None, digest
    if previous is not None:
        length = min(n, len(previous[0]))
        checks.check(all(np.array_equal(a[:length], b[:length]) for a, b in zip(trace, previous)), "budget_prefix", label)
    trajectory_seed = 4040000 + 1000 * run_index + map_id
    action_seed = 3030000 + 1000 * run_index + map_id
    checks.check(np.array_equal(initial, pool[run_index, map_id]), "paired_initial_map", label)
    initial_cursor = cursors[run_index, map_id]
    if rep == "wide":
        checks.check((cursor_trace == -1).all(), "wide_no_cursor", label)
    else:
        checks.check(np.array_equal(cursor_trace[0], initial_cursor), "paired_initial_cursor", label)
    if rep == "narrow":
        checks.check(np.array_equal(cursor_trace[1:], narrow_cursor_prefix(trajectory_seed)[:n - 1]), "narrow_cursor_rng", label)
    if agent == "random":
        random_actions = (uniform_prefix(action_seed)[:n] * ACTION_COUNTS[rep]).astype(np.int16)
        checks.check(np.array_equal(actions, random_actions), "random_action_rng", label)
    fraction = budget / 100
    cap = max(int(fraction * CELLS), 1)
    initial_board, final_board = board_of(initial), board_of(final)
    endpoints = []
    for board, array in ((initial_board, initial), (final_board, final)):
        if board not in pinned_cache:
            as_tiles = helper.get_string_map(array, ["empty", "solid"])
            locations = helper.get_tile_locations(as_tiles, ["empty", "solid"])
            pinned_cache[board] = (int(helper.calc_num_regions(as_tiles, locations, ["empty"])),
                                   int(helper.calc_longest_path(as_tiles, locations, ["empty"])))
        pinned = pinned_cache[board]
        checks.equal(upstream_stats(board), pinned, "independent_vs_pinned_endpoint", label)
        endpoints.append(pinned)
    (initial_regions, initial_path), (final_regions, final_path) = endpoints
    initial_exact, final_exact = exact_diameter(initial_board), exact_diameter(final_board)
    path_delta, exact_delta = final_path - initial_path, final_exact - initial_exact
    success = final_regions == 1 and path_delta >= 20
    exact_success = final_regions == 1 and exact_delta >= 20
    replay_final, edits, unique = replay(rep, initial_board, endpoints[0], actions, rewards, cursor_trace,
                                        cap, initial_cursor, checks, label)
    checks.check(replay_final == final_board, "replay_final_map", label)
    reward = float(sum(rewards.tolist()))
    checks.equal(reward, float(5 * (abs(initial_regions - 1) - abs(final_regions - 1)) + path_delta), "reward_telescoping", label)
    edit_cap = edits == cap
    iteration_cap = n == cap * CELLS
    checks.check(edits <= cap and n <= cap * CELLS and (success or edit_cap or iteration_cap), "native_termination", label)
    checkpoint_step = 0 if agent == "random" else int(agent.split("_")[1])
    checkpoint_sha = "none" if agent == "random" else checkpoints.get((rep, seed, checkpoint_step), "missing")
    row = dict(budget=fraction, trajectory_seed=trajectory_seed, action_seed=action_seed,
               initial_regions=initial_regions, final_regions=final_regions, connected=int(final_regions == 1),
               initial_path=initial_path, final_path=final_path, path_delta=path_delta, initial_exact=initial_exact,
               final_exact=final_exact, exact_delta=exact_delta, success=int(success), exact_success=int(exact_success),
               reward_sum=reward, successful_edits=edits, steps=n,
               hamming_fraction=float(np.mean(initial != final)), unique_edited_fraction=unique / CELLS,
               goal_reached=success, edit_cap_reached=edit_cap, iteration_cap_reached=iteration_cap, terminated=True,
               truncated=False, max_changes=cap, max_iterations=cap * CELLS, initial_map_sha=array_hash(initial),
               final_map_sha=array_hash(final), wall_seconds=float(result["wall_seconds"]),
               agent=agent, rep=rep, seed=seed, map_id=map_id, checkpoint_step=checkpoint_step,
               checkpoint_sha=checkpoint_sha, episode_id=episode_id(*key))
    checks.check(math.isfinite(row["wall_seconds"]) and row["wall_seconds"] >= 0, "wall_seconds_metadata", label)
    checks.equal(sorted(result), sorted([*row, "artifact_sha"]), "result_columns", label)
    for field, value in row.items():
        checks.equal(result.get(field), value, "result_value", f"{label}/{field}")
    csv_values(row, original, checks, "episode_csv_value", label)
    return row, trace, digest


def pool_checks(project, maps, cursors, helper, checks):
    file = project / "reproduction_binary/protocol_lock/final_evaluation_manifest.csv"
    expected = {(str(run + 1), str(map_id)) for run, map_id in itertools.product(range(3), range(40))}
    rows = index_csv(file, ("run", "map_id"), expected, checks)
    checks.check(maps.shape == (3, 40, SIZE, SIZE) and maps.dtype == np.uint8 and np.isin(maps, (0, 1)).all(), "pool_schema", "maps")
    checks.check(cursors.shape == (3, 40, 2) and cursors.dtype.kind in "iu" and ((cursors >= 0) & (cursors < SIZE)).all(), "pool_schema", "cursors")
    map_hashes = set()
    for run, map_id in itertools.product(range(3), range(40)):
        array = maps[run, map_id]
        digest = array_hash(array)
        map_hashes.add(digest)
        row = rows.get((str(run + 1), str(map_id)))
        if row is None:
            continue
        x, y = cursors[run, map_id]
        board = board_of(array)
        regions, path = upstream_stats(board)
        for field, value in dict(sha256_uint8_C_order=digest, cursor_x=x, cursor_y=y,
                                 trajectory_seed=4040000 + 1000 * run + map_id, action_seed=3030000 + 1000 * run + map_id,
                                 initial_regions=regions, initial_path_upstream=path, initial_exact_diameter=exact_diameter(board)).items():
            checks.equal(row[field], str(value), "pool_manifest", f"{run}/{map_id}/{field}")
    checks.equal(len(map_hashes), 120, "pool_unique_maps", "SHA256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    project, out = args.project.resolve(), args.out.resolve()
    if out.parent != project or not out.name.startswith("analysis_results_"):
        parser.error("--out must be an analysis_results_* directory directly under --project")
    out.mkdir(exist_ok=True)
    evaluation = project / "evaluation_10m_20m_v1"
    source = project / "reproduction_binary"
    sys.path.insert(0, str(source))
    from ported import helper
    started = time.perf_counter()
    checks = Checks()
    input_hashes = {}
    manifest, checkpoints = verify_sources(project, evaluation, checks, input_hashes)
    with np.load(source / "protocol_lock/final_evaluation_inputs.npz", allow_pickle=False) as archive:
        maps, cursors = archive["maps"], archive["cursors_xy"]
    pool_checks(project, maps, cursors, helper, checks)
    names = ("episodes.csv", "per_run.csv", "mean_sd.csv", "paired_10m_20m.csv", "success_curves.png")
    for path in [*(evaluation / name for name in names), source / "protocol_lock/final_evaluation_manifest.csv"]:
        input_hashes[str(path.relative_to(project))] = sha(path)
    keys = set(itertools.product(AGENTS, REPS, SEEDS, BUDGETS, range(40)))
    expected = {episode_id(*key) for key in keys}
    root = evaluation / "episodes"
    observed = {path.name for path in root.iterdir()}
    for missing in sorted(expected - observed):
        checks.check(False, "missing_episode", missing)
    for extra in sorted(observed - expected):
        checks.check(False, "uncommitted_episode" if extra.startswith("pending_") else "unexpected_episode", extra)
    raw_csv = index_csv(evaluation / "episodes.csv", ("episode_id",), {(name,) for name in expected}, checks)
    recorded_ids = Counter()
    episode_rows = []
    trace_hashes = []
    pinned_cache = {}
    for agent, rep, seed, map_id in itertools.product(AGENTS, REPS, SEEDS, range(40)):
        previous = None
        for budget in BUDGETS:
            key = agent, rep, seed, budget, map_id
            name = episode_id(*key)
            folder = root / name
            if name not in observed:
                previous = None
                continue
            try:
                expected_files = {"result.json", "trace.npz", "before_after.png"}
                checks.equal(sorted(p.name for p in folder.iterdir()), sorted(expected_files), "committed_files", name)
                result = read_json(folder / "result.json")
                recorded_ids[result["episode_id"]] += 1
                row, previous, digest = audit_episode(folder, key, maps, cursors, checkpoints,
                    raw_csv.get((name,)), previous, checks, helper, pinned_cache)
                trace_hashes.append({"episode_id": name, "trace_sha256": digest, "result_sha256": sha(folder / "result.json")})
                if row is not None:
                    episode_rows.append(row)
            except (OSError, ValueError, KeyError, TypeError, IndexError, zipfile.BadZipFile) as error:
                checks.check(False, "episode_unreadable", name, repr(error))
                previous = None
        if len(episode_rows) % 440 == 0:
            print(f"Audit: {len(episode_rows)}/{len(expected)} episodes; {len(checks.issues)} issues", flush=True)
    for name, count in sorted(recorded_ids.items()):
        if count > 1:
            checks.check(False, "duplicate_result_id", name, count)
    checks.equal(len(episode_rows), len(expected), "recomputed_total", "episodes")
    count_by_agent = Counter(row["agent"] for row in episode_rows)
    for agent in AGENTS:
        checks.equal(count_by_agent[agent], 3960, "episode_count", agent)
    write_csv(out / "EPISODES_TINH_LAI.csv", episode_rows)
    write_csv(out / "HASH_EPISODE.csv", trace_hashes)
    if len(episode_rows) == len(expected):
        from summarize_pcgrl import verify_aggregates
        verify_aggregates(evaluation, episode_rows, checks)
    for relative, digest in input_hashes.items():
        checks.equal(sha(project / relative), digest, "input_unchanged_during_audit", relative)
    write_json(out / "DAU_VAO_VA_PHIEN_BAN.json", {
        "input_files_sha256": input_hashes, "per_episode_hashes": "HASH_EPISODE.csv",
        "python": platform.python_version(), "platform": platform.platform(),
        "analysis_versions": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib", "Pillow")},
        "evaluator_versions_recorded": manifest["versions"],
        "evaluator_device_recorded": manifest["device"],
        "upstream_commit": read_json(source / "protocol_lock/locked_protocol.json")["upstream_commit"],
        "audit_script_sha256": sha(Path(__file__)),
    })
    report = dict(status="PASS" if not checks.issues else "FAIL", expected=len(expected),
        recomputed=len(episode_rows), counts_by_agent=count_by_agent, folder_entries=len(observed),
        actions_audited=sum(row["steps"] for row in episode_rows), edits_audited=sum(row["successful_edits"] for row in episode_rows),
        distinct_endpoint_maps=len(pinned_cache), check_counts=checks.counts, issues=checks.issues,
        elapsed_seconds=time.perf_counter() - started,
        scope_limits=["PPO probabilities were not stored and were not recomputed. Verified action ranges, paired seed provenance, prefix consistency and replay of the saved actions.",
                      "Wall seconds are metadata and cannot be independently reconstructed.",
                      "Exact success labels the saved terminal state under upstream stopping rules."])
    write_json(out / "KIEM_TRA_TOAN_VEN.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("issues", "scope_limits", "check_counts")}), flush=True)
    return int(bool(checks.issues))


if __name__ == "__main__":
    sys.exit(main())

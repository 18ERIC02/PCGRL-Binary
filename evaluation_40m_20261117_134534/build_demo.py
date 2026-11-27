"""Select fixed paired cases and export fully materialized replay frames."""
from itertools import product
import os

import numpy as np

from analyze import NAMES, KEY, episodes
from provenance import HERE, PROJECT, PROFILE, FINAL, BUDGETS, SEEDS, sha, index, require, read_csv, read_json, check_sha
from audit_pcgrl import board_of, exact_diameter, upstream_stats, write_json, write_csv, MOVES
from replay_core import occupancy_frames


GROUPS = {"all_success": "Cả bốn đạt", "mixed": "Có cấu hình đạt và trượt", "all_failure": "Cả bốn trượt"}


def chosen_cases(table):
    chosen = {}
    priority = ((20,), tuple(b for b in BUDGETS if b not in (0, 20)), (0,))
    for budgets in priority:
        for seed, map_id, budget in product(SEEDS, range(40), budgets):
            rows = [table[p, FINAL, seed, budget, map_id] for p in PROFILE]
            hits = sum(row["success"] for row in rows)
            group = "all_success" if hits == 4 else "all_failure" if hits == 0 else "mixed"
            chosen.setdefault(group, rows)
    return chosen


def frame_cursors(rep, actions, cursors_before, trajectory_seed):
    after = None
    if rep == "narrow":
        rng = np.random.default_rng(trajectory_seed)
        rng.choice([0, 1], size=(14, 14), p=[.5, .5])
        rng.integers(14, size=2)
        moved = rng.integers(14, size=(len(actions), 2))
        require(np.array_equal(cursors_before[1:], moved[:-1]), "Narrow replay cursor sequence differs")
        after = moved[-1]
    elif rep == "turtle":
        after = cursors_before[-1].copy()
        if actions[-1] < len(MOVES):
            after = np.clip(after + MOVES[actions[-1]], 0, 13)
    elif rep == "wide":
        after = [-1, -1]
    require(after is not None, f"Unrecognized representation {rep}")
    return np.vstack((cursors_before, after)).astype(np.int16)


def export(row, target, source_sha):
    p, rep = row["profile"], row["rep"]
    path = PROJECT / row["trace_path"]
    check_sha(path, source_sha)
    with np.load(path, allow_pickle=False) as trace:
        initial, final, actions, rewards, positions = (trace[k] for k in ("initial", "final", "actions", "rewards", "cursors_xy"))
    maps = occupancy_frames(initial, actions, positions, rep)
    require(np.array_equal(final, maps[-1]), f"Wrong replay terminal map: {row['episode_key']}")
    positions = frame_cursors(rep, actions, positions, int(row["trajectory_seed"]))
    boards = [board_of(board) for board in maps]
    upstream, exact = {}, {}
    for board in set(boards):
        upstream[board] = upstream_stats(board)
        exact[board] = exact_diameter(board)
    regions, path_lengths = np.array([upstream[board] for board in boards], dtype=np.int16).T
    exact_lengths = np.array([exact[board] for board in boards], dtype=np.int16)
    path_gain, exact_gain = path_lengths - path_lengths[0], exact_lengths - exact_lengths[0]
    edits = np.r_[0, np.cumsum(np.any(maps[:-1] != maps[1:], axis=(1, 2)))].astype(np.int32)
    cum_rewards = np.r_[0., np.cumsum(rewards)]
    goal, goal_exact = (regions == 1) & (path_gain >= 20), (regions == 1) & (exact_gain >= 20)
    terminated = np.zeros(len(maps), dtype=bool)
    terminated[-1] = row["terminated"] == "True"
    truncated = np.zeros(len(maps), dtype=bool)
    truncated[-1] = row["truncated"] == "True"
    checks = {"initial_regions": regions[0], "final_regions": regions[-1], "initial_path": path_lengths[0],
              "final_path": path_lengths[-1], "initial_exact": exact_lengths[0], "final_exact": exact_lengths[-1],
              "path_delta": path_gain[-1], "exact_delta": exact_gain[-1], "successful_edits": edits[-1],
              "steps": len(actions), "reward_sum": cum_rewards[-1], "success": goal[-1], "exact_success": goal_exact[-1]}
    require(all(float(row[k]) == v for k, v in checks.items()), f"Replay metrics differ: {row['episode_key']}")
    np.savez_compressed(target, initial=initial, final=final, maps=maps, actions=actions, rewards=rewards,
                        cursors_xy=positions, regions=regions, path_upstream=path_lengths, gain_upstream=path_gain,
                        diameter_bfs=exact_lengths, gain_bfs=exact_gain, cumulative_edits=edits, cumulative_reward=cum_rewards,
                        upstream_goal=goal, bfs_goal=goal_exact, terminated=terminated, truncated=truncated)
    fields = ("profile", "rep", "seed", "map_id", "budget_pct", "checkpoint_step", "checkpoint_sha", "episode_key",
              "initial_map_sha", "final_map_sha", "action_seed", "trajectory_seed", "steps", "successful_edits",
              "max_changes", "max_iterations", "success", "exact_success", "stop_reasons")
    write_json(target.with_suffix(".json"), {**{k: row[k] for k in fields}, "name": NAMES[p],
               "episode_trace_sha256": source_sha, "replay_sha256": sha(target)})
    return initial, final


def contact_sheet(group, rows, boards, target):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 5, figsize=(13.4, 4.05), layout="constrained")
    for ax, board in zip(axes, boards):
        ax.imshow(board, interpolation="nearest", cmap=ListedColormap(["#fbf6ea", "#273b50"]), vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#a1adbf")
    axes[0].set_title(f"Map khởi tạo\n{rows[0]['initial_regions']} vùng trống", fontsize=10)
    for ax, row in zip(axes[1:], rows):
        goal = "Đạt" if row["success"] else "Trượt"
        ax.set_title(f"{NAMES[row['profile']]}\n{goal} · {row['final_regions']} vùng", fontsize=10)
        ax.set_xlabel(f"Δ upstream {row['path_delta']:+.0f} · Δ BFS {row['exact_delta']:+.0f}", fontsize=9)
    first = rows[0]
    fig.suptitle(f"{GROUPS[group]} · Seed {first['seed']} · Map {first['map_id']:02d} · Ngân sách {first['budget_pct']}%",
                 fontsize=14, fontweight="bold", color="#233850")
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    rows = episodes()
    catalog = HERE / "episode_hashes.csv"
    check_sha(catalog, read_json(HERE / "audit.json")["episode_hash_catalog_sha256"])
    destination = HERE / "demo"
    destination.mkdir(exist_ok=True)
    traces = index(read_csv(catalog), ("episode_key",))
    groups = chosen_cases(index(rows, KEY))
    output = []
    for group in GROUPS:
        if group not in groups:
            continue
        rows, initials, finals = groups[group], [], []
        require(len({row["initial_map_sha"] for row in rows}) == 1, f"Demo maps differ: {group}")
        for row in rows:
            p = row["profile"]
            check = traces[row["episode_key"],]
            require(check["trace_path"] == row["trace_path"], "Demo trace reference differs")
            replay = destination / f"{group}_{p}.npz"
            initial, final = export(row, replay, check["trace_sha256"])
            initials.append(initial)
            finals.append(final)
            output.append({"group": group, "seed": row["seed"], "budget_pct": row["budget_pct"], "map_id": row["map_id"],
                           "initial_map_sha": row["initial_map_sha"], "profile": p, "steps": row["steps"],
                           "success": row["success"], "exact_success": row["exact_success"], "stop_reasons": row["stop_reasons"],
                           "episode_key": row["episode_key"], "trace": replay.name, "replay_sha256": sha(replay)})
        require(all(np.array_equal(initials[0], board) for board in initials[1:]), "Demo initial map arrays differ")
        contact_sheet(group, rows, [initials[0], *finals], destination / f"{group}.png")
    write_csv(destination / "selection.csv", output)
    write_json(destination / "selection_status.json", {"selected": list(groups), "unavailable": [g for g in GROUPS if g not in groups],
               "rule_sha256": sha(HERE / "QUY_TAC_CHON_DEMO.md"), "replay_files": len(output)})
    print(f"DEMO {len(output)} replay files from {len(groups)} paired cases", flush=True)


if __name__ == "__main__":
    main()

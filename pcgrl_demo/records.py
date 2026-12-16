"""Frames, bounded trajectory storage, audited replay, and separate exports."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import time
from uuid import uuid4

import numpy as np

from .catalog import BUDGETS, CELLS, EVALUATION, GROUPS, MILESTONES, PROFILES, SIZE, map_sha, read_csv, read_json, require, sha256


FIELD_DTYPES = {
    "regions": np.int16, "path_upstream": np.int16, "gain_upstream": np.int16,
    "diameter_bfs": np.int16, "gain_bfs": np.int16, "cumulative_edits": np.int32,
    "cumulative_reward": np.float64, "upstream_goal": np.bool_, "bfs_goal": np.bool_,
    "terminated": np.bool_, "truncated": np.bool_,
}
REASONS = {"goal": "Đạt mục tiêu upstream", "edit_cap": "Chạm giới hạn sửa",
           "iteration_cap": "Chạm giới hạn bước", "truncated": "Episode bị cắt"}
MOVES = ("Sang trái", "Sang phải", "Lên", "Xuống")


def action_target(rep, action, cursor):
    if rep == "wide":
        y, x = divmod(int(action) // 2, SIZE)
        return x, y
    if (rep == "narrow" and action > 0) or (rep == "turtle" and action >= 4):
        return cursor
    return None


def action_text(profile, action, target):
    if action is None:
        return "Chờ bước đầu tiên"
    rep = PROFILES[profile][1]
    if target is not None:
        tile = action % 2 if rep == "wide" else action - (1 if rep == "narrow" else 4)
        x, y = target
        return f"Ghi {'tường' if tile else 'ô trống'} · x={x}, y={y}"
    return "Bỏ qua ô" if rep == "narrow" else MOVES[action]


@dataclass(frozen=True)
class Frame:
    profile: str
    board: np.ndarray
    step: int
    cursor: tuple[int, int] | None
    action: int | None
    target: tuple[int, int] | None
    changed: tuple[int, int] | None
    regions: int
    upstream: int
    upstream_gain: int
    diameter: int
    diameter_gain: int
    edits: int
    max_changes: int
    max_iterations: int
    total_reward: float
    upstream_goal: bool
    bfs_goal: bool
    ended: bool
    reasons: tuple[str, ...]


class Trace:
    def __init__(self, metadata, arrays, steps):
        self.metadata = metadata
        self.arrays = arrays
        self.steps = steps

    @classmethod
    def blank(cls, metadata):
        n = metadata["max_iterations"]
        arrays = {name: np.empty(n + 1, dtype=dtype) for name, dtype in FIELD_DTYPES.items()}
        arrays.update(maps=np.empty((n + 1, SIZE, SIZE), dtype=np.uint8),
                      cursors_xy=np.empty((n + 1, 2), dtype=np.int16),
                      actions=np.empty(n, dtype=np.int16), rewards=np.empty(n, dtype=np.float64),
                      uniforms=np.empty(n, dtype=np.float64))
        return cls(metadata, arrays, -1)

    def record(self, board, cursor, info, diameter, *, action=None, reward=0., uniform=0., terminated=False, truncated=False):
        t = self.steps + 1
        arrays = self.arrays
        arrays["maps"][t] = board
        arrays["cursors_xy"][t] = (-1, -1) if cursor is None else cursor
        upstream = int(info["path-length"])
        regions = int(info["regions"])
        if t:
            arrays["actions"][t - 1], arrays["rewards"][t - 1], arrays["uniforms"][t - 1] = action, reward, uniform
        path_gain = upstream - int(arrays["path_upstream"][0]) if t else 0
        diameter_gain = diameter - int(arrays["diameter_bfs"][0]) if t else 0
        total_reward = float(arrays["cumulative_reward"][t - 1]) + reward if t else 0.
        values = dict(regions=regions, path_upstream=upstream, gain_upstream=path_gain,
                      diameter_bfs=diameter, gain_bfs=diameter_gain, cumulative_edits=int(info["changes"]),
                      cumulative_reward=total_reward, upstream_goal=bool(info.get("goal_reached", False)),
                      bfs_goal=regions == 1 and diameter_gain >= 20, terminated=terminated, truncated=truncated)
        for name, value in values.items():
            arrays[name][t] = value
        if terminated or truncated:
            flags = (("goal", "goal_reached"), ("edit_cap", "change_budget_reached"),
                     ("iteration_cap", "iteration_budget_reached"))
            reasons = [name for name, key in flags if info[key]]
            if truncated:
                reasons.append("truncated")
            require(bool(reasons), "Môi trường kết thúc thiếu lý do")
            self.metadata["stop_reasons"] = "+".join(reasons)
        self.steps = t

    def frame(self, tick):
        t = max(0, min(tick, self.steps))
        a = self.arrays
        board = a["maps"][t]
        rep = PROFILES[self.metadata["profile"]][1]
        cursor = tuple(map(int, a["cursors_xy"][t])) if rep != "wide" else None
        action = int(a["actions"][t-1]) if t else None
        target = action_target(rep, action, tuple(map(int, a["cursors_xy"][t - 1]))) if t else None
        changed = None
        if t:
            difference = np.argwhere(board != a["maps"][t - 1])
            if len(difference):
                y, x = map(int, difference[0])
                changed = (x, y)
        ended = bool(a["terminated"][t] or a["truncated"][t])
        reasons = tuple(self.metadata["stop_reasons"].split("+")) if ended else ()
        return Frame(self.metadata["profile"], board.copy(), t, cursor, action, target, changed,
                     int(a["regions"][t]), int(a["path_upstream"][t]), int(a["gain_upstream"][t]),
                     int(a["diameter_bfs"][t]), int(a["gain_bfs"][t]), int(a["cumulative_edits"][t]),
                     int(self.metadata["max_changes"]), int(self.metadata["max_iterations"]),
                     float(a["cumulative_reward"][t]), bool(a["upstream_goal"][t]), bool(a["bfs_goal"][t]), ended, reasons)

    def export(self, tick):
        t = min(tick, self.steps)
        fields = {name: array[:t if name in ("actions", "rewards", "uniforms") else t + 1]
                  for name, array in self.arrays.items() if name not in ("initial", "final")}
        return dict(fields, initial=fields["maps"][0], final=fields["maps"][-1])


def check_replay(row, trace, fixed_map):
    meta, n, a = trace.metadata, trace.steps, trace.arrays
    profile = row["profile"]
    _, rep, _, actions = PROFILES[profile]
    expected_fields = {*FIELD_DTYPES, "initial", "final", "maps", "actions", "rewards", "cursors_xy"}
    require(set(a) == expected_fields and n > 0 and n <= int(meta["max_iterations"]), "Trace replay sai schema hoặc độ dài")
    require(a["maps"].shape == (n + 1, SIZE, SIZE) and a["maps"].dtype == np.uint8 and np.isin(a["maps"], (0, 1)).all()
            and a["actions"].shape == a["rewards"].shape == (n,)
            and a["actions"].dtype == np.int16 and ((a["actions"] >= 0) & (a["actions"] < actions)).all()
            and a["rewards"].dtype == np.float64 and np.isfinite(a["rewards"]).all()
            and a["cursors_xy"].shape == (n + 1, 2)
            and all(a[name].shape == (n + 1,) for name in FIELD_DTYPES), "Mảng replay sai kích thước hoặc giá trị")
    board, cursor, init = fixed_map
    require(np.array_equal(a["initial"], a["maps"][0]) and np.array_equal(board, a["initial"])
            and np.array_equal(a["final"], a["maps"][-1]) and map_sha(a["final"]) == meta["final_map_sha"]
            and int(meta["action_seed"]) == init["default_action_seed"] and int(meta["trajectory_seed"]) == init["trajectory_seed"],
            "Map hoặc seed replay sai manifest")
    require((a["cursors_xy"] == -1).all() if rep == "wide" else (
        tuple(a["cursors_xy"][0]) == cursor and ((a["cursors_xy"] >= 0) & (a["cursors_xy"] < SIZE)).all()),
        "Con trỏ replay sai manifest")
    last = trace.frame(n)
    require(last.ended and a["terminated"][-1] and not a["terminated"][:-1].any() and not a["truncated"].any()
            and last.upstream_goal == bool(int(row["success"])) and last.bfs_goal == bool(int(row["exact_success"]))
            and last.edits == int(meta["successful_edits"]) and "+".join(last.reasons) == row["stop_reasons"],
            "Trạng thái cuối replay sai manifest")


class ReplayLibrary:
    def __init__(self, catalog):
        self.catalog = catalog
        self.rule = catalog.evidence("QUY_TAC_CHON_DEMO.md").read_text(encoding="utf-8")
        rows = read_csv(catalog.evidence("demo/selection.csv"))
        self.rows = {(r["group"], r["profile"]): r for r in rows}
        require(len(rows) == len(self.rows) == 12 and set(self.rows) == {(g, p) for g in GROUPS for p in PROFILES},
                "Bộ demo cần đủ ba nhóm × bốn cấu hình")
        self.loaded = {}

    def group(self, group):
        require(group in GROUPS, "Nhóm replay không hợp lệ")
        if group in self.loaded:
            return self.loaded[group]
        traces = {}
        for profile in PROFILES:
            row = self.rows[group, profile]
            source = self.catalog.evidence(f"demo/{row['trace']}")
            meta = read_json(self.catalog.evidence(f"demo/{source.stem}.json"))
            seed, map_id, budget = (int(row[name]) for name in ("seed", "map_id", "budget_pct"))
            checkpoint = self.catalog.models[profile, seed, MILESTONES[-1]]
            require(meta["profile"] == profile and meta["seed"] == seed and meta["map_id"] == map_id
                    and meta["budget_pct"] == budget and budget in BUDGETS and meta["episode_key"] == row["episode_key"]
                    and meta["checkpoint_sha"] == checkpoint["model_sha"] and meta["checkpoint_step"] == MILESTONES[-1]
                    and meta["replay_sha256"] == row["replay_sha256"] == self.catalog.bundle[f"demo/{source.name}"]
                    and meta["initial_map_sha"] == row["initial_map_sha"] and int(meta["steps"]) == int(row["steps"]),
                    "Metadata demo không khớp nguồn đã kiểm toán")
            fixed_map = self.catalog.fixed_map(seed, map_id, budget)
            meta.update(name=PROFILES[profile][0], mode="replay", selection_group=group, map_init=fixed_map[2], source_path=str(source))
            with np.load(source, allow_pickle=False) as data:
                trace = Trace(meta, {name: data[name] for name in data.files}, int(row["steps"]))
            check_replay(row, trace, fixed_map)
            traces[profile] = trace
        seeds_maps = {(t.metadata["seed"], t.metadata["map_id"], t.metadata["budget_pct"], t.metadata["initial_map_sha"])
                      for t in traces.values()}
        successes = sum(t.frame(t.steps).upstream_goal for t in traces.values())
        require(len(seeds_maps) == 1 and ((group == "all_success" and successes == 4)
                or (group == "mixed" and 0 < successes < 4) or (group == "all_failure" and successes == 0)),
                "Bốn trace trong nhóm không khớp khóa map hoặc nhãn lựa chọn")
        self.loaded[group] = traces
        return traces


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def unique():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]


def new_session(root, metadata, board, cursor):
    session = root / f"demo_{unique()}"
    session.mkdir(parents=True, exist_ok=False)
    initial = session / "initial.npz"
    np.savez_compressed(initial, initial=board, cursor_xy=np.asarray(cursor, dtype=np.int16))
    write_json(session / "session.json", {**metadata, "initial_map_sha": map_sha(board), "initial_npz_sha256": sha256(initial)})
    return session


def before_after_image(path, initial, after, profile):
    from PIL import Image, ImageDraw, ImageFont
    from .presentation import DISPLAY_NAMES

    colors = np.array([(250, 244, 231), (33, 49, 63)], dtype=np.uint8)
    tiles = np.repeat(np.repeat(colors[np.concatenate((initial, after), axis=1)], 18, axis=0), 18, axis=1)
    width = SIZE * 18
    image = Image.new("RGB", (2 * width + 24, width + 45), (255, 255, 255))
    image.paste(Image.fromarray(tiles[:, :width]), (6, 39))
    image.paste(Image.fromarray(tiles[:, width:]), (width + 18, 39))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("segoeui.ttf", 16)
    except OSError:
        font = ImageFont.load_default(size=16)
    draw.text((6, 8), "Bản đồ ban đầu", font=font, fill="#243545")
    draw.text((width + 18, 8), DISPLAY_NAMES[profile], font=font, fill="#243545")
    image.save(path)


def snapshot(session, traces, tick):
    name = f"frame_{tick:05d}_{unique()}"
    target = session / name
    staging = session / f"pending_{name}"
    staging.mkdir()
    index = {}
    for profile, trace in traces.items():
        arrays, frame = trace.export(tick), trace.frame(tick)
        npz, png = staging / f"{profile}.npz", staging / f"{profile}_before_after.png"
        np.savez_compressed(npz, **arrays)
        before_after_image(png, arrays["initial"], arrays["final"], profile)
        info = {**trace.metadata, "steps": frame.step, "successful_edits": frame.edits,
                "ended": frame.ended, "stop_reasons": "+".join(frame.reasons), "success": frame.upstream_goal,
                "exact_success": frame.bfs_goal, "final_map_sha": map_sha(arrays["final"]),
                "reward_sum": frame.total_reward, "trace_sha256": sha256(npz), "png_sha256": sha256(png)}
        write_json(staging / f"{profile}.json", info)
        index[profile] = info
    write_json(staging / "COMMITTED.json", {"frame": tick, "results": index})
    for attempt in range(20):
        try:
            staging.rename(target)
            break
        except PermissionError as error:
            if attempt == 19 or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(.05)
    return target

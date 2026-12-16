"""Resolve only audited local checkpoints and frozen demonstration inputs."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EVALUATION = PROJECT / "evaluation_40m_20261117_134534"
SOURCE = PROJECT / "reproduction_binary"
WIDE_SOURCE = PROJECT / "main_training_wide_cnn2"
SEEDS = (42, 1042, 2042)
MILESTONES = (20_480_000, 40_960_000)
BUDGETS = tuple(range(0, 101, 10))
SIZE = 14
CELLS = SIZE * SIZE
PROFILES = {
    "narrow_cnn2": ("Narrow - CNN", "narrow", 28, 3),
    "turtle_cnn2": ("Turtle - CNN", "turtle", 28, 6),
    "wide_fullyconv2": ("Wide - FullyConv", "wide", 14, 392),
    "wide_cnn2": ("Wide - CNN", "wide", 28, 392),
}
GROUPS = {"all_success": "Cả bốn đạt", "mixed": "Kết quả khác nhau", "all_failure": "Cả bốn trượt"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha(path, expected):
    actual = sha256(path)
    require(actual == expected, f"Sai SHA-256 của {Path(path).name}: {path}")
    return actual


def map_sha(board):
    return hashlib.sha256(board.tobytes(order="C")).hexdigest()


def within(root, name):
    path = (root / name).resolve()
    path.relative_to(root.resolve())
    return path


class Catalog:
    def __init__(self):
        manifest_path = EVALUATION / "manifest.json"
        self.manifest_sha = sha256(manifest_path)
        self.manifest = read_json(manifest_path)
        audit = read_json(EVALUATION / "audit.json")
        status = read_json(EVALUATION / "evaluation_status.json")
        require(audit["status"] == "PASS" and not audit["issues"] and status["status"] == "COMPLETE"
                and status["completed"] == 5280 and audit["episode_counts"]["40960000"] == 5280
                and audit["manifest_sha256"] == status["manifest_sha256"] == self.manifest_sha,
                "Manifest không gắn với lượt đánh giá đã kiểm toán")
        models = [r for source in ("new_models", "reference_models") for r in self.manifest[source]
                  if r["step"] in MILESTONES]
        self.models = {(r["profile"], r["seed"], r["step"]): r for r in models}
        expected = {(p, s, t) for p in PROFILES for s in SEEDS for t in MILESTONES}
        require(len(models) == len(self.models) == 24 and set(self.models) == expected,
                "Manifest phải có đủ 24 checkpoint demo")
        self.bundle = read_json(EVALUATION / "bundle_sha256.json")
        require(self.bundle["manifest.json"] == self.manifest_sha, "Manifest không khớp gói bàn giao")
        self.cases = {(r["seed"], r["map_id"], r["budget_pct"]): r for r in self.manifest["cases"]}
        require(len(self.cases) == len(self.manifest["cases"]) == 1320, "Thiếu trường hợp seed–map–ngân sách")
        self._pool = None

    def evidence(self, name):
        path = within(EVALUATION, name)
        verify_sha(path, self.bundle[name])
        return path

    def check_runtime(self):
        expected = self.manifest["version_info"]
        actual = {package: importlib.metadata.version(package) for package in expected["libraries"]}
        require(platform.python_version() == expected["python"] and actual == expected["libraries"]
                and self.manifest["device"] == "cpu" and self.manifest["torch_threads"] == 2,
                "Phiên bản .venv hoặc cấu hình inference khác lượt đánh giá")
        pinned = self.manifest["source_sha256"]
        files = ["reproduction_binary/environment.py", "reproduction_binary/policies.py", self.manifest["protocol"],
                 "main_training_wide_cnn2/wide_cnn2.py", "main_training_wide_cnn2/pcgrl_checkpoint.py",
                 "main_training_wide_cnn2/pcgrl_config.py", "main_training_wide_cnn2/pcgrl_runtime_io.py",
                 "hardware_benchmark/resources.py"]
        files.extend(name for name in pinned if name.startswith("reproduction_binary/ported/") and name.endswith(".py"))
        for name in files:
            verify_sha(within(PROJECT, name), pinned[name])
        protocol = read_json(within(PROJECT, self.manifest["protocol"]))
        require(protocol["evaluation"]["budgets"] == [b / 100 for b in BUDGETS]
                and protocol["environment"]["target_path_increase"] == 20,
                "Thông số Binary khác giao thức đã khóa")

    def verified_checkpoint(self, key):
        require(key in self.models, f"Không có checkpoint {key}")
        item = self.models[key]
        folder = within(PROJECT, item["path"])
        marker_path = folder / "COMMITTED.json"
        verify_sha(marker_path, item["marker_sha"])
        marker = read_json(marker_path)
        require(marker["reason"] == "complete" and marker["signatures"] == item["signatures"]
                and marker["signatures"]["timesteps"] == key[2]
                and marker["files"] == {"model.zip": item["model_sha"], "runtime.pkl": item["runtime_sha"]},
                f"Danh tính checkpoint khác manifest: {folder}")
        for name, digest in marker["files"].items():
            verify_sha(folder / name, digest)
        return folder / "model.zip", item

    def fixed_map(self, group_seed, map_id, budget_pct):
        import numpy as np

        require((group_seed, map_id, budget_pct) in self.cases, "Nhóm map, map ID hoặc ngân sách không hợp lệ")
        case = self.cases[group_seed, map_id, budget_pct]
        if self._pool is None:
            pool = within(PROJECT, self.manifest["pool"])
            verify_sha(pool, self.manifest["pool_sha256"])
            with np.load(pool, allow_pickle=False) as data:
                maps, cursors = data["maps"], data["cursors_xy"]
            path = SOURCE / "protocol_lock/final_evaluation_manifest.csv"
            verify_sha(path, self.bundle["source_evidence/reproduction_binary/protocol_lock/final_evaluation_manifest.csv"])
            rows = {(int(r["run"]) - 1, int(r["map_id"])): r for r in read_csv(path)}
            require(maps.shape == (3, 40, SIZE, SIZE) and cursors.shape == (3, 40, 2) and len(rows) == 120,
                    "Bộ map cố định có shape hoặc chỉ mục không hợp lệ")
            self._pool = maps, cursors, rows
        maps, cursors, rows = self._pool
        group = SEEDS.index(group_seed)
        board, cursor = maps[group, map_id].copy(), tuple(map(int, cursors[group, map_id]))
        row = rows[group, map_id]
        require(case["group"] == group and tuple(case["pool_cursor_xy"]) == cursor
                and map_sha(board) == case["initial_map_sha"] == row["sha256_uint8_C_order"]
                and int(row["trajectory_seed"]) == case["trajectory_seed"] and int(row["action_seed"]) == case["action_seed"],
                "Map đầu, con trỏ hoặc RNG khác manifest")
        init = {"source": "frozen_pool", "map_group_seed": group_seed, "map_id": map_id,
                "map_seed": int(row["generator_seed"]), "reset_attempt": int(row["reset_attempt_1_based"]),
                "empty_probability": float(row["empty_probability_used"]), "generator": row["generator"],
                "pool_sha256": self.manifest["pool_sha256"], "trajectory_seed": case["trajectory_seed"],
                "default_action_seed": case["action_seed"]}
        return board, cursor, init

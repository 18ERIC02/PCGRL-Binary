"""Step the actual local policy and environment on demand, without training."""
from dataclasses import asdict, dataclass
import os
import sys
from time import perf_counter_ns

import numpy as np

from .catalog import BUDGETS, CELLS, MILESTONES, PROFILES, SEEDS, SOURCE, WIDE_SOURCE, Catalog, map_sha, require
from .geometry import exact_geometry
from .records import Trace, new_session, snapshot


@dataclass(frozen=True)
class Setup:
    profiles: tuple[str, ...] = tuple(PROFILES)
    model_seed: int = 42
    checkpoint_step: int = MILESTONES[-1]
    budget_pct: int = 20
    source: str = "frozen_pool"
    map_group_seed: int = 42
    map_id: int = 0
    map_seed: int = 20_261_117
    action_seed: int | None = None

    def validate(self):
        require(self.profiles == tuple(PROFILES) or (len(self.profiles) == 1 and self.profiles[0] in PROFILES),
                "Chọn một cấu hình hoặc cả bốn cấu hình")
        require(self.model_seed in SEEDS and self.checkpoint_step in MILESTONES and self.budget_pct in BUDGETS,
                "Seed model, checkpoint hoặc ngân sách không hợp lệ")
        require(self.source in ("frozen_pool", "new_seed") and self.map_group_seed in SEEDS
                and 0 <= self.map_id < 40 and 0 <= self.map_seed <= 2**64 - 1
                and (self.action_seed is None or 0 <= self.action_seed <= 2**64 - 1), "Seed hoặc ID bản đồ không hợp lệ")


@dataclass
class Slot:
    env: object
    observation: np.ndarray
    policy: object
    trace: Trace
    diameter: int

    def cursor(self):
        rep = self.env.unwrapped._rep
        return (int(rep._x), int(rep._y)) if self.env.unwrapped.representation != "wide" else None


class Engine:
    def __init__(self, export_root):
        self.catalog = Catalog()
        self.catalog.check_runtime()
        sys.path[:0] = [str(SOURCE), str(WIDE_SOURCE)]
        import torch
        from stable_baselines3 import PPO
        from environment import make_env
        from policies import DenseCNN, PCGRLCNNPolicy, WideCNN, policy_metadata
        from wide_cnn2 import FixedWidePadding, WideCnn2Network, WideCnn2Policy
        from pcgrl_checkpoint import digest
        from pcgrl_runtime_io import memory, system

        torch.set_num_threads(2)
        self.torch, self.ppo = torch, PPO
        self.make_env, self.wide_padding, self.digest = make_env, FixedWidePadding, digest
        self.memory, self.system, self.policy_metadata = memory, system, policy_metadata
        self.types = {"narrow_cnn2": (PCGRLCNNPolicy, DenseCNN), "turtle_cnn2": (PCGRLCNNPolicy, DenseCNN),
                      "wide_fullyconv2": (PCGRLCNNPolicy, WideCNN), "wide_cnn2": (WideCnn2Policy, WideCnn2Network)}
        self.export_root = export_root
        self.policies = {}
        self.slots = {}
        self.session = None
        self.tick = 0

    def load(self, key):
        if key in self.policies:
            policy, metadata = self.policies[key]
            return policy, {**metadata, "cache_hit": True}
        started = perf_counter_ns()
        path, item = self.catalog.verified_checkpoint(key)
        model = self.ppo.load(str(path), device="cpu")
        profile, seed, milestone = key
        _, rep, size, actions = PROFILES[profile]
        expected_policy, expected_network = self.types[profile]
        variant = "wide_cnn2_fixed_padding" if profile == "wide_cnn2" else "snapshot"
        policy = model.policy
        require(type(policy) is expected_policy and type(policy.network) is expected_network
                and model.seed == seed and model.num_timesteps == milestone
                and policy.cnn_variant == variant and policy.representation == rep and not policy.normalize_images
                and policy.observation_space.shape == (1, size, size) and policy.action_space.n == actions,
                f"Policy hoặc spaces sai cấu hình: {profile}, seed {seed}")
        policy.set_training_mode(False)
        policy.requires_grad_(False)
        signatures = self.signatures(policy)
        require(all(item["signatures"][name] == value for name, value in signatures.items()),
                f"Chữ ký trọng số hoặc Adam khác COMMITTED.json: {path}")
        metadata = {"profile": profile, "model_seed": seed, "checkpoint_step": milestone, "checkpoint": item["path"],
                    "checkpoint_sha256": item["model_sha"], "runtime_sha256": item["runtime_sha"],
                    "marker_sha256": item["marker_sha"], "policy": self.policy_metadata(policy), **signatures,
                    "load_ms": (perf_counter_ns() - started) / 1e6}
        # Keep the frozen policy and its Adam state, without retaining PPO's rollout buffer.
        self.policies[key] = (policy, metadata)
        return policy, {**metadata, "cache_hit": False}

    def signatures(self, policy):
        return {"weights": self.digest(policy.state_dict()), "optimizer": self.digest(policy.optimizer.state_dict())}

    def inputs(self, setup):
        if setup.source == "frozen_pool":
            board, cursor, info = self.catalog.fixed_map(setup.map_group_seed, setup.map_id, setup.budget_pct)
        else:
            # Same Wide reset stream as the evaluation pool generator. Use the first
            # random-probability map, generated by the second native reset of the stream.
            generator = self.make_env("wide")
            try:
                generator.reset(seed=setup.map_seed)
                core = generator.unwrapped
                require(core._prob._random_probs, "BinaryProblem không ở chế độ random_probs")
                p_empty = float(core._prob._prob["empty"])
                generator.reset()
                board = core._rep._map.copy()
            finally:
                generator.close()
            cursor_seed = setup.map_seed + 5_050_000
            cursor = tuple(map(int, np.random.default_rng(cursor_seed).integers(0, 14, size=2)))
            info = {"source": "new_seed", "map_seed": setup.map_seed, "map_id": None, "map_group_seed": None,
                    "generator": "BinaryEnv(wide), random_probs=True", "reset_attempt": 2, "empty_probability": p_empty,
                    "cursor_seed": cursor_seed, "trajectory_seed": setup.map_seed, "default_action_seed": 3_030_000}
        return board, cursor, {**info, "cursor_xy": list(cursor), "initial_map_sha": map_sha(board),
                               "action_seed": setup.action_seed if setup.action_seed is not None else info["default_action_seed"]}

    def prepare(self, setup, progress):
        setup.validate()
        self.close_rollout()
        start = perf_counter_ns()
        board, cursor, init = self.inputs(setup)
        self.uniforms = np.random.default_rng(init["action_seed"]).random(CELLS ** 2)
        self.initial, self.init = board, init
        self.models = {}
        self.device = {"device": "cpu", "torch_threads": self.torch.get_num_threads(),
                       "versions": self.catalog.manifest["version_info"], "manifest_sha256": self.catalog.manifest_sha,
                       "sampling": "PCG64 inverse CDF stochastic, float64 normalization"}
        diameter = exact_geometry(board.tobytes()).diameter
        try:
            for i, profile in enumerate(setup.profiles, start=1):
                name, rep, size, actions = PROFILES[profile]
                progress(f"Đang chuẩn bị {i}/{len(setup.profiles)} · {name}")
                policy, self.models[profile] = self.load((profile, setup.model_seed, setup.checkpoint_step))
                env = self.make_env(rep, change_percentage=setup.budget_pct / 100)
                if profile == "wide_cnn2":
                    env = self.wide_padding(env)
                try:
                    options = {"initial_map": board.copy()}
                    if rep != "wide":
                        options["cursor"] = cursor
                    obs, info = env.reset(seed=init["trajectory_seed"], options=options)
                    cap = max(int(setup.budget_pct / 100 * CELLS), 1)
                    require(np.array_equal(env.unwrapped._rep._map, board)
                            and env.observation_space.contains(obs) and tuple(obs.shape) == (1, size, size)
                            and env.action_space.n == actions and info["max_changes"] == cap and info["max_iterations"] == cap * CELLS,
                            "Reset demo không khớp bản đồ, preprocessing hoặc ngân sách")
                    metadata = {**self.models[profile], "mode": "live", "rep": rep, "budget_pct": setup.budget_pct,
                                "map_init": init, "action_seed": init["action_seed"], "trajectory_seed": init["trajectory_seed"],
                                "max_changes": cap, "max_iterations": cap * CELLS, "initial_map_sha": map_sha(board)}
                    trace = Trace.blank(metadata)
                    slot = Slot(env, obs, policy, trace, diameter)
                    require(rep == "wide" or slot.cursor() == cursor, "Con trỏ reset sai")
                    trace.record(board, slot.cursor(), info, diameter)
                    self.slots[profile] = slot
                except Exception:
                    env.close()
                    raise
            self.session = new_session(self.export_root, {"mode": "live", "setup": asdict(setup), "map_init": init,
                                                          "models": self.models, **self.device}, board, cursor)
        except Exception:
            self.close_rollout()
            raise
        self.tick = 0
        self.saved_tick = -1
        return {**self.frames(), "initial": self.initial, "map_init": init, "session": str(self.session),
                "models": self.models, "device": self.device, "prepare_ms": (perf_counter_ns() - start) / 1e6}

    def sample(self, slot, uniform):
        with self.torch.inference_mode():
            tensor, _ = slot.policy.obs_to_tensor(slot.observation)
            probabilities = slot.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy().astype(np.float64)
        probabilities /= probabilities.sum()
        cdf = np.cumsum(probabilities)
        cdf[-1] = 1.0
        return min(int(np.searchsorted(cdf, uniform, side="right")), len(probabilities) - 1)

    def advance(self):
        require(self.session is not None and self.slots, "Cần chuẩn bị model và map")
        start = perf_counter_ns()
        times = {}
        for profile, slot in self.slots.items():
            trace = slot.trace
            if trace.arrays["terminated"][trace.steps] or trace.arrays["truncated"][trace.steps]:
                continue
            uniform = self.uniforms[trace.steps]
            t0 = perf_counter_ns()
            action = self.sample(slot, uniform)
            t1 = perf_counter_ns()
            slot.observation, reward, terminated, truncated, info = slot.env.step(action)
            board = slot.env.unwrapped._rep._map
            t2 = perf_counter_ns()
            if info["changes"] != trace.arrays["cumulative_edits"][trace.steps]:
                geometry = exact_geometry(board.tobytes())
                require(geometry.regions == info["regions"], "Số vùng BFS khác môi trường Binary")
                slot.diameter = geometry.diameter
            trace.record(board, slot.cursor(), info, slot.diameter, action=action, reward=float(reward), uniform=uniform,
                         terminated=terminated, truncated=truncated)
            t3 = perf_counter_ns()
            times[profile] = ((t1-t0)/1e6, (t2-t1)/1e6, (t3-t2)/1e6)
        if times:
            self.tick += 1
        output = self.frames()
        output.update(times=times, worker_ms=(perf_counter_ns() - start) / 1e6)
        if output["ended"]:
            output["saved"] = str(self.save())
        return output

    def frames(self):
        frames = [slot.trace.frame(self.tick) for slot in self.slots.values()]
        return {"frames": frames, "tick": self.tick, "ended": bool(frames) and all(frame.ended for frame in frames)}

    def save(self):
        require(self.session is not None, "Chưa có phiên để lưu")
        if self.saved_tick != self.tick:
            self.saved_path = snapshot(self.session, {profile: slot.trace for profile, slot in self.slots.items()}, self.tick)
            self.saved_tick = self.tick
        return self.saved_path

    def describe(self):
        return {"pid": os.getpid(), "cache_size": len(self.policies), "tick": self.tick, "memory": self.memory(os.getpid()),
                "system": self.system(), "current_signatures": {p: self.signatures(s.policy) for p, s in self.slots.items()}}

    def close_rollout(self):
        try:
            if self.session is not None and self.tick > 0:
                self.save()
        finally:
            for slot in self.slots.values():
                slot.env.close()
            self.slots.clear()
            self.session = None
            self.tick = 0

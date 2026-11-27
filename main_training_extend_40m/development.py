"""Adapt the existing development review to the restored model's representation."""
import csv
import time

from campaign_io import now, sha, unique, write_json


def run_review(model, run, cfg, stopped, factory, development_maps):
    import numpy as np
    import torch
    from PIL import Image
    from pcgrl_checkpoint import rng_state, restore_rng
    from pcgrl_development import exact_diameter

    saved = rng_state()
    was_training = model.policy.training
    folder = run / "development_reviews" / f"step_{model.num_timesteps:010d}_{unique()}"
    folder.mkdir()
    with np.load(development_maps, allow_pickle=False) as archive:
        maps = archive["maps"]
    rows, initials, finals = [], [], []
    model.policy.set_training_mode(False)
    env = None
    try:
        env = factory()
        for map_id in range(10):
            if stopped():
                break
            seed = 6070000 + cfg["seed"] * 100 + map_id
            options = {"initial_map": maps[map_id]}
            if cfg["representation"] != "wide":
                options["cursor"] = [7, 7]
            obs, _ = env.reset(seed=seed, options=options)
            core = env.unwrapped
            initial = core._rep._map.copy()
            path_start = int(core._rep_stats["path-length"])
            exact_start = exact_diameter(initial)
            rng = np.random.default_rng(seed + 10_000_000)
            n_actions = env.action_space.n
            counts = np.zeros(n_actions, dtype=int)
            reward_sum, steps = 0, 0
            started = time.perf_counter()
            complete = False
            while steps % 64 != 0 or not stopped():
                with torch.no_grad():
                    tensor, _ = model.policy.obs_to_tensor(obs)
                    probabilities = model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy()
                action = min(int(np.searchsorted(np.cumsum(probabilities, dtype=np.float64), rng.random())), n_actions - 1)
                obs, reward, terminated, truncated, info = env.step(action)
                counts[action] += 1
                reward_sum += reward
                steps += 1
                if terminated or truncated:
                    complete = True
                    break
            if not complete:
                break
            final = core._rep._map.copy()
            delta = int(core._rep_stats["path-length"]) - path_start
            exact_delta = exact_diameter(final) - exact_start
            regions = int(core._rep_stats["regions"])
            rows.append({"map_id": map_id, "seed": seed, "timesteps": model.num_timesteps, "reward": reward_sum,
                         "regions": regions, "upstream_path_delta": delta, "exact_diameter_delta": exact_delta,
                         "upstream_goal": regions == 1 and delta >= 20, "bfs_goal": regions == 1 and exact_delta >= 20,
                         "changes": info["changes"], "episode_steps": steps, "hamming_fraction": float(np.mean(final != initial)),
                         "wall_seconds": time.perf_counter() - started})
            initials.append(initial)
            finals.append(final)
            write_json(folder / f"actions_{map_id:02d}.json", counts.tolist(), new=True)
            for name, array in (("initial", initial), ("final", final)):
                image = np.repeat(np.repeat((1 - array) * 255, 12, axis=0), 12, axis=1).astype(np.uint8)
                Image.fromarray(image).save(folder / f"{map_id:02d}_{name}.png")
        if rows:
            with (folder / "episodes.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        np.savez_compressed(folder / "maps.npz", initial=np.asarray(initials), final=np.asarray(finals))
        write_json(folder / "review.json", {"complete": len(rows) == 10, "maps_completed": len(rows),
                   "smoke_only": False, "development_pool_sha256": sha(development_maps), "final_pool_used": False,
                   "timesteps": model.num_timesteps, "created_utc": now()}, new=True)
    finally:
        if env is not None:
            env.close()
        model.policy.set_training_mode(was_training)
        restore_rng(saved)
    return len(rows) == 10, str(folder)

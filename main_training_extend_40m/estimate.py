"""Measure completed campaigns from actual session deltas and update logs."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean

from campaign_io import GIB, PROJECT, ROOT, now, read_json, require, sha, write_json
from hardware import available, preflight
from plan import INTERVAL, PRODUCTION, PROFILES, SOURCE_STEP, STRIDE, TARGET_STEP, validate_manifest


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def size_on_disk(paths):
    return sum(path.stat().st_size for path in paths if path.is_file())


def peak(samples, name):
    return max((sample.get("process_memory", {}).get(name, 0) for sample in samples), default=0)


def session_statistics(run, sessions, index, reviews):
    session = sessions[index]
    metadata = read_json(session / "session.json")
    init_path = session / "initial_state.json"
    result_path = session / "result.json"
    status_path = session / "status.json"
    result = read_json(result_path) if result_path.exists() else None
    status = read_json(status_path) if status_path.exists() else {}
    if not init_path.exists():
        return
    initial = read_json(init_path)
    start = initial["signatures"]["timesteps"]
    updates = session / "updates.csv"
    rows = []
    if updates.exists():
        with updates.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    require([int(row["timesteps"]) for row in rows] == list(range(start + STRIDE, start + (len(rows) + 1) * STRIDE, STRIDE)),
            f"Update log is not contiguous: {session}")
    observed_end = start + len(rows) * STRIDE
    if result is not None:
        require(result["timesteps"] == observed_end, f"Result and logged update counts differ: {session}")
        effective_end = observed_end
    else:
        require(index + 1 < len(sessions), f"No later resumed session for interrupted session: {session}")
        later = read_json(sessions[index + 1] / "initial_state.json")
        effective_end = later["signatures"]["timesteps"]
        require(start <= effective_end <= observed_end, f"Invalid rollback interval: {session}")
    t0 = timestamp(metadata["created_utc"])
    t1 = timestamp((result or status)["utc"])
    rollout = sum(float(row["rollout_seconds"]) for row in rows)
    optimizer = sum(float(row["update_seconds"]) for row in rows)
    wall = result["wall_seconds"] if result else (t1 - t0).total_seconds()
    dev = sum(row["inference_seconds"] for row in reviews if t0 <= row["created"] <= t1)
    init = result["init_seconds"] if result else None
    dev_count = sum(t0 <= row["created"] <= t1 for row in reviews)
    samples_path = session / "resources.jsonl"
    samples = []
    if samples_path.exists():
        samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines()]
    samples = [row for row in samples if row.get("process_memory")]
    rss = peak(samples, "peak_rss")
    private = peak(samples, "peak_private_commit")
    allocated = max((int(row["cuda_peak_allocated"]) for row in rows), default=0)
    reserved = max((int(row["cuda_peak_reserved"]) for row in rows), default=0)
    gpu = [row["gpu"] for row in samples if "gpu" in row]
    return {
        "session": str(session.relative_to(PROJECT)), "state": result["state"] if result else "INTERRUPTED_WITHOUT_RESULT",
        "start_utc": t0.isoformat(), "end_utc": t1.isoformat(), "start_step": start, "last_logged_step": observed_end,
        "retained_end_step": effective_end, "logged_transitions": observed_end - start,
        "retained_transitions": effective_end - start, "rolled_back_logged_transitions": observed_end - effective_end,
        "rollout_seconds": rollout, "optimizer_seconds": optimizer, "process_wall_seconds": wall,
        "wall_source": "result.wall_seconds" if result else "session creation to last status (lower bound)",
        "init_seconds": init, "development_inference_seconds": dev, "completed_development_reviews": dev_count,
        "other_seconds": wall - rollout - optimizer - dev - (init or 0.0),
        "working_set_peak_bytes": rss, "private_commit_peak_bytes": private,
        "cuda_allocated_peak_bytes": allocated, "cuda_reserved_peak_bytes": reserved,
        "system_ram_min_bytes": min((row["system"]["physical_available"] for row in samples), default=None),
        "system_commit_headroom_min_bytes": min(
            (row["system"]["commit_limit"] - row["system"]["commit_total"] for row in samples), default=None),
        "gpu_total_used_peak_mib": max((row["used_mib"] for row in gpu), default=None),
        "gpu_temp_peak_c": max((row["temperature_c"] for row in gpu), default=None),
        "session_log_bytes": size_on_disk(session.rglob("*")),
    }


def reviews_for(run):
    rows = []
    for path in sorted((run / "development_reviews").glob("*/review.json")):
        review = read_json(path)
        episodes = path.parent / "episodes.csv"
        if not review["complete"] or not episodes.is_file():
            continue
        require(review["final_pool_used"] is False, f"Unexpected evaluation pool: {path}")
        with episodes.open(newline="", encoding="utf-8") as stream:
            seconds = sum(float(row["wall_seconds"]) for row in csv.DictReader(stream))
        rows.append({"created": timestamp(review["created_utc"]), "inference_seconds": seconds})
    return rows


def measure(job):
    run = PROJECT / job["source"]["run"]
    sessions = sorted(path for path in (run / "sessions").iterdir() if (path / "initial_state.json").exists())
    old_reviews = reviews_for(run)
    stats = [session_statistics(run, sessions, index, old_reviews) for index in range(len(sessions))]
    start, end = stats[0]["start_step"], stats[-1]["retained_end_step"]
    expected_start = 0 if job["profile"] == "wide_cnn2" else 10_240_000
    retained = sum(row["retained_transitions"] for row in stats)
    require(start == expected_start and retained == end - start and end == SOURCE_STEP, f"Unexpected historical coverage: {run}")
    active = sum(row["process_wall_seconds"] for row in stats)
    logged = sum(row["logged_transitions"] for row in stats)
    collect_train = sum(row["rollout_seconds"] + row["optimizer_seconds"] for row in stats)
    between = sum(max(0, (timestamp(b["start_utc"]) - timestamp(a["end_utc"])).total_seconds())
                  for a, b in zip(stats, stats[1:]))
    fps = retained / active
    next_steps = TARGET_STEP - SOURCE_STEP
    source = PROJECT / job["source"]["checkpoint"]
    source_checkpoint_size = size_on_disk(source.iterdir())
    log_size = sum(row["session_log_bytes"] for row in stats)
    planned_checkpoints = next_steps // INTERVAL + 1
    return {
        "run_id": job["run_id"], "profile": job["profile"], "seed": job["seed"], "observed_start_step": start,
        "observed_terminal_step": end, "sessions": len(stats), "logged_transitions": logged, "net_transitions": retained,
        "rollback_logged_transitions": logged - retained, "process_wall_seconds": active,
        "rollout_and_optimizer_seconds": collect_train, "between_sessions_seconds": between,
        "development_inference_seconds": sum(row["development_inference_seconds"] for row in stats),
        "known_initialization_seconds": sum(row["init_seconds"] or 0.0 for row in stats),
        "other_seconds_including_io": sum(row["other_seconds"] for row in stats),
        "rollout_optimizer_fps": logged / collect_train, "effective_net_fps": fps,
        "added_20m_hours_estimate": next_steps / fps / 3600,
        "working_set_peak_bytes": max(row["working_set_peak_bytes"] for row in stats),
        "private_commit_peak_bytes": max(row["private_commit_peak_bytes"] for row in stats),
        "cuda_allocated_peak_bytes": max(row["cuda_allocated_peak_bytes"] for row in stats),
        "cuda_reserved_peak_bytes": max(row["cuda_reserved_peak_bytes"] for row in stats),
        "checkpoint_payload_bytes": source_checkpoint_size, "planned_checkpoints": planned_checkpoints,
        "projected_checkpoint_bytes": planned_checkpoints * source_checkpoint_size,
        "projected_log_bytes": math.ceil(log_size * next_steps / retained),
    }, stats


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    _, manifest = validate_manifest(PRODUCTION)
    runs, sessions = [], []
    for job in manifest["jobs"]:
        log, raw = measure(job)
        runs.append(log)
        sessions.extend({"run_id": job["run_id"], **row} for row in raw)
    profiles = {}
    for profile in PROFILES:
        group = [row for row in runs if row["profile"] == profile]
        ram = max(row["working_set_peak_bytes"] for row in group)
        commit = max(row["private_commit_peak_bytes"] for row in group)
        gpu = max(row["cuda_reserved_peak_bytes"] for row in group)
        checkpoints = sum(row["projected_checkpoint_bytes"] for row in group)
        logs = sum(row["projected_log_bytes"] for row in group)
        largest_run_disk = max(row["projected_checkpoint_bytes"] + row["projected_log_bytes"] for row in group)
        profiles[profile] = {
            "net_fps": sum(row["net_transitions"] for row in group) / sum(row["process_wall_seconds"] for row in group),
            "mean_hours_per_run": mean(row["added_20m_hours_estimate"] for row in group),
            "hours_three_runs": sum(row["added_20m_hours_estimate"] for row in group),
            "working_set_peak_bytes": ram, "private_commit_peak_bytes": commit, "cuda_reserved_peak_bytes": gpu,
            "projected_checkpoint_bytes": checkpoints, "projected_log_bytes": logs,
            "preflight_minimum_bytes": {
                "ram_available": max(2 * GIB, ram + GIB),
                "commit_headroom": max(4 * GIB, commit + int(2.25 * GIB)),
                "gpu_free": gpu + 512 * 1024 ** 2,
                "disk_free": largest_run_disk + GIB,
            },
        }
    hardware = available()
    estimates = {"measured_utc": now(), "profiles": profiles, "runs": runs, "observed_hardware": hardware,
                 "hours_all_runs": sum(row["added_20m_hours_estimate"] for row in runs),
                 "checkpoint_bytes_all_runs": sum(row["projected_checkpoint_bytes"] for row in runs),
                 "log_bytes_all_runs": sum(row["projected_log_bytes"] for row in runs),
                 "limits": [
                     "9 source runs use only the 10.24M→20.48M continuation logs; Wide–Cnn2 uses 0→20.48M.",
                     "Incomplete session wall is a lower bound to last status. Logged rollback consumes compute but contributes zero net transitions.",
                     "Time between sessions is excluded. Machine-off time cannot be isolated from gaps or passive logs.",
                     "Old logs time rollout and optimizer separately. Development sums recorded completed episodes. Other includes checkpoint I/O, review overhead, logging, and unmeasured init.",
                     "Short-term resource measurements and historical rates are projections; policy behavior and machine load can change.",
                 ]}
    estimates["current_per_profile"] = {}
    for profile in PROFILES:
        try:
            preflight(profile, estimates, hardware)
            estimates["current_per_profile"][profile] = "PASS"
        except RuntimeError as error:
            estimates["current_per_profile"][profile] = str(error)
    write_csv(ROOT / "historical_sessions.csv", sessions)
    write_csv(ROOT / "time_by_run.csv", runs)
    write_json(ROOT / "RESOURCE_ESTIMATE.json", estimates, new=True)
    for profile, data in profiles.items():
        print(f"{profile}: {data['net_fps']:.1f} net transitions/s, "
              f"{data['mean_hours_per_run']:.2f} h/run, {data['hours_three_runs']:.2f} h/3 runs")
    print(f"{estimates['hours_all_runs']:.2f} hours total, current hardware {hardware}")


if __name__ == "__main__":
    main()

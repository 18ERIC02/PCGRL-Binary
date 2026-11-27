"""Exercise the production wait/stop/resume path on bounded, isolated CUDA jobs."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from campaign_io import (LEGACY_LOCKS, PROJECT, PYTHON, ROOT, LockBusy, file_lock, learner_lock, lock_status,
                         now, read_json, require, sha, unique, write_json)
from checkpoint import latest_saved, verify_marker_files, verify_source
from hardware import available, preflight
from identity import fingerprint
from plan import (PRODUCTION, PROFILES, SOURCE_STEP, STRIDE, check_sha, require_venv, validate_manifest, write_campaign)
from queue_runs import new_session, record_exit, spawn

PS = "pwsh.exe"
SCRIPT = ROOT / "Run-40M.ps1"
COMPARE_FIELDS = ("timesteps", "epochs", "optimizer_steps", "progress_remaining", "rollout_sha256",
                  "train/learning_rate", "train/clip_range", "train/clip_range_vf", "train/loss",
                  "train/approx_kl", "train/entropy_loss", "train/policy_gradient_loss", "train/value_loss")


def create_validation(campaign, reference, jobs, updates):
    metadata = {key: reference[key] for key in ("schema", "starting_step", "target_step", "python", "versions", "source_sha256")}
    write_campaign(campaign, {**metadata, "mode": "validation", "created_utc": now()},
                   [{**job, "end_step": SOURCE_STEP + updates * STRIDE} for job in jobs])


def ps_command(campaign, action="Run"):
    return [PS, "-NoLogo", "-NoProfile", "-File", str(SCRIPT), "-Action", action, "-ValidationCampaign", str(campaign)]


def ps_wait(campaign, log_file, action="Run"):
    with log_file.open("x", encoding="utf-8") as stream:
        return subprocess.run(ps_command(campaign, action), cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT).returncode


def latest_session(campaign, job):
    return max((campaign / "runs" / job["run_id"] / "sessions").iterdir())


def supervisor_events(campaign):
    supervisor = max((campaign / "supervisors").iterdir())
    data = [json.loads(line) for line in (supervisor / "campaign.jsonl").read_text(encoding="utf-8").splitlines()]
    return supervisor, data


def test_queue(campaign, jobs, folder):
    code = ps_wait(campaign, folder / "continuous_powershell.log")
    require(code == 0, f"Sequential PowerShell validation failed: {folder / 'continuous_powershell.log'}")
    supervisor, events = supervisor_events(campaign)
    order = [(event["event"], event.get("run_id")) for event in events
             if event["event"] in ("learner_started", "learner_exited", "verified_complete")]
    expected = [(event, job["run_id"]) for job in jobs
                for event in ("learner_started", "learner_exited", "verified_complete")]
    require(order == expected and events[-1]["event"] == "queue_finished" and events[-1]["exit_code"] == 0,
            "Queue started another job before the previous verified exit")
    sessions = {job["run_id"]: latest_session(campaign, job) for job in jobs}
    for job in jobs:
        session = sessions[job["run_id"]]
        result = read_json(session / "result.json")
        exit_data = read_json(session / "process_exit.json")
        require(result["timesteps"] == SOURCE_STEP + 4 * STRIDE and result["state"] == "COMPLETE"
                and exit_data["exit_code"] == 0 and exit_data["wait_returned"] is True,
                f"Missing completion or process wait: {session}")
    require(ps_wait(campaign, folder / "skip_complete_powershell.log", "Resume") == 0, "Repeat launch did not skip COMPLETE")
    skip_supervisor, again = supervisor_events(campaign)
    require([event["run_id"] for event in again if event["event"] == "skip_complete"] == list(sessions)
            and not any(event["event"] == "learner_started" for event in again),
            "A COMPLETE validation job started again")
    return sessions, {"status": "PASS", "order": order, "verified_jobs": len(jobs),
                      "queue_log": str(supervisor / "campaign.jsonl"), "skip_log": str(skip_supervisor / "campaign.jsonl")}


def split_and_stop(campaign, first, folder, second=None):
    log_file = folder / f"{first['profile']}_stop_powershell.log"
    run = campaign / "runs" / first["run_id"]
    lock_evidence = {}
    sent = False
    with log_file.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen(ps_command(campaign), cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT)
        while child.poll() is None:
            sessions = sorted((run / "sessions").iterdir())
            if sessions and not lock_evidence and (sessions[-1] / "initial_state.json").exists():
                init = read_json(sessions[-1] / "initial_state.json")
                owner = lock_status(ROOT / "learner.lock")
                require(owner.get("held") and owner.get("pid") == init["pid"], "Learner owner not locked during validation")
                for path in (campaign / "supervisor.lock", ROOT / "learner.lock", *LEGACY_LOCKS):
                    try:
                        with file_lock(path, read_only=path in LEGACY_LOCKS):
                            raise AssertionError(f"A second writer acquired {path}")
                    except LockBusy:
                        lock_evidence[str(path.relative_to(PROJECT))] = "rejected while original learner was live"
            if sessions and not sent:
                status_path = sessions[-1] / "status.json"
                if status_path.exists() and read_json(status_path).get("timesteps", 0) >= SOURCE_STEP + STRIDE:
                    stop_log = folder / f"{first['profile']}_stop_command.log"
                    require(ps_wait(campaign, stop_log, "Stop") == 0, f"Stop command failed: {stop_log}")
                    sent = True
            time.sleep(.10)
        code = child.wait()
    require(sent and code == 20 and len(lock_evidence) == 4, f"Safe stop or lock test failed: {log_file}")
    prefix = latest_session(campaign, first)
    stopped = read_json(prefix / "result.json")
    require(stopped["state"] == "STOPPED" and 0 < stopped["timesteps"] - SOURCE_STEP < 4 * STRIDE,
            f"Unexpected stop boundary: {prefix}")
    supervisor, events = supervisor_events(campaign)
    require(any(event["event"] == "verified_safe_stop" for event in events)
            and [event["run_id"] for event in events if event["event"] == "learner_started"] == [first["run_id"]],
            "Queue admitted another learner after stop")
    if second is not None:
        require(not any((campaign / "runs" / second["run_id"] / "sessions").iterdir()), "Stop did not block the second job")
    return prefix, lock_evidence, str(supervisor / "campaign.jsonl")


def incomplete_checkpoints(run, valid):
    parent = run / "checkpoints"
    staging = parent / ".pending_step_9999999999_interrupted"
    missing = parent / "step_9999999998_before_marker"
    truncated = parent / "step_9999999997_truncated_marker"
    for folder in (staging, missing, truncated):
        folder.mkdir()
        (folder / "model.zip").write_bytes(b"unfinished")
    (staging / "COMMITTED.json").write_bytes((valid / "COMMITTED.json").read_bytes())
    (truncated / "COMMITTED.json").write_text('{"schema": 1, "signatures":', encoding="utf-8")
    return sorted(path.name for path in (staging, missing, truncated))


def updates(session):
    with (session / "updates.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare_paths(continuous, prefix, resumed):
    full, partial, end = (read_json(path / "result.json") for path in (continuous, prefix, resumed))
    restart = read_json(resumed / "initial_state.json")
    left = updates(continuous)
    right = updates(prefix) + updates(resumed)
    matched = {field: len(left) == len(right) == 4 and [row[field] for row in left] == [row[field] for row in right]
               for field in COMPARE_FIELDS}
    signatures = {key: value == end["signatures"][key] for key, value in full["signatures"].items()}
    report = {
        "pids": [record["pid"] for record in (full, partial, end)],
        "origin": {"continuous": str(continuous), "prefix": str(prefix), "resumed": str(resumed)},
        "initial_signature_match": read_json(continuous / "initial_state.json")["signatures"]
                                   == read_json(prefix / "initial_state.json")["signatures"],
        "equal_boundary_on_resume": partial["signatures"] == restart["signatures"],
        "final_bitwise_signature_match": signatures, "compared_update_fields": matched,
        "stop_step": partial["timesteps"], "end_step": end["timesteps"],
        "first_progress_remaining": float(left[0]["progress_remaining"]),
        "first_update_schedule": {field: float(left[0][f"train/{field}"])
                                  for field in ("learning_rate", "clip_range", "clip_range_vf")},
    }
    report["status"] = "PASS" if (len(set(report["pids"])) == 3 and report["initial_signature_match"]
                       and report["equal_boundary_on_resume"] and all(signatures.values()) and all(matched.values())) else "FAIL"
    return report


def restore_every_source(reference, folder, earlier_restores):
    rest = [job for job in reference["jobs"] if job["run_id"] not in earlier_restores]
    campaign = folder / "restore_only"
    create_validation(campaign, reference, rest, 0)
    restored = dict(earlier_restores)
    for job in rest:
        session = new_session(campaign, job, set(), None)
        with (session / "console.log").open("x", encoding="utf-8") as log:
            child = spawn(campaign, job, session, None, log, restore_only=True)
            code = child.wait()
        record_exit(session, child, code)
        require(code == 0, f"Restore-only failed for {job['run_id']}: {session / 'console.log'}")
        result = read_json(session / "result.json")
        require(result["state"] == "RESTORED" and result["added_transitions"] == 0, f"Unexpected restore test: {session}")
        restored[job["run_id"]] = str(session / "initial_state.json")
        print(f"Source restored {job['run_id']} at {result['signatures']['timesteps']}", flush=True)
    require(len(restored) == 12, "Incomplete source restore tests")
    return restored


def test_rejected_checksum(reference, folder, source):
    # The original checkpoint remains read-only. The damaged copy stays in validation.
    path, marker = verify_source(source)
    damaged = folder / "checksum_negative"
    damaged.mkdir()
    for name in ("model.zip", "runtime.pkl"):
        (damaged / name).write_bytes((path / name).read_bytes())
    with (damaged / "model.zip").open("ab") as stream:
        stream.write(b"fault injection")
    try:
        verify_marker_files(damaged, marker)
    except RuntimeError as error:
        require("SHA-256 mismatch" in str(error), f"Unexpected checksum failure: {error}")
        return str(error)
    raise AssertionError("Invalid payload passed checksum verification")


def main():
    global PS
    if len(sys.argv) == 3 and sys.argv[1] == "--powershell":
        PS = str(Path(sys.argv[2]).resolve())
    elif len(sys.argv) != 1:
        raise SystemExit("Usage: validate.py [--powershell <exe>]")
    require_venv()
    production, reference = validate_manifest(PRODUCTION)
    require(not (ROOT / "READINESS.json").exists(), "This campaign already has readiness evidence")
    require(all(not any((production / "runs" / job["run_id"] / "sessions").iterdir())
                and not any((production / "runs" / job["run_id"] / "checkpoints").iterdir())
                for job in reference["jobs"]), "Production has already started")
    folder = ROOT / "validation" / unique()
    folder.mkdir(parents=True)
    try:
        with learner_lock():
            pass
        current = fingerprint(reference)
        estimators = read_json(ROOT / "RESOURCE_ESTIMATE.json")
        resources = available()
        for profile in PROFILES:
            preflight(profile, estimators, resources)
        jobs = [job for job in reference["jobs"] if job["seed"] == 42]
        campaign = folder / "continuous_queue"
        create_validation(campaign, reference, jobs, 4)
        sessions, queue = test_queue(campaign, jobs, folder)
        print("Sequential PowerShell queue passed four jobs and complete-skip rerun.", flush=True)
        comparisons = {}
        for job in jobs:
            profile = job["profile"]
            split = folder / f"split_{profile}"
            queued_after = jobs[1] if profile == "narrow_cnn2" else None
            split_jobs = [job] if queued_after is None else [job, queued_after]
            create_validation(split, reference, split_jobs, 4)
            prefix, locks, stop_log = split_and_stop(split, job, folder, queued_after)
            original = Path(read_json(prefix / "result.json")["checkpoint"])
            ignored = incomplete_checkpoints(split / "runs" / job["run_id"], original)
            selected, _, found = latest_saved(split, job)
            require(selected == original and found == ignored, "A partial checkpoint shadowed the safe-stop checkpoint")
            log = folder / f"{profile}_resume_powershell.log"
            require(ps_wait(split, log, "Resume") == 0, f"Split continuation failed: {log}")
            resume = latest_session(split, job)
            initial = read_json(resume / "initial_state.json")
            require(Path(initial["source_checkpoint"]).resolve() == original and not initial["from_20m_source"],
                    "Continuation did not use the last committed checkpoint")
            _, events = supervisor_events(split)
            require(any(e["event"] == "ignored_uncommitted" and e["entries"] == ignored for e in events),
                    "No evidence of partial checkpoint filtering")
            report = compare_paths(sessions[job["run_id"]], prefix, resume)
            report.update(ignored_incomplete=ignored, learner_and_supervisor_locks=locks, stop_log=stop_log,
                          stopped_before_successor=queued_after["run_id"] if queued_after else None)
            write_json(folder / f"{profile}_resume.json", report, new=True)
            require(report["status"] == "PASS", f"Short resume diverged for {profile}")
            comparisons[profile] = report
            print(f"{profile}: independent resume and trace comparison PASS at {report['end_step']}", flush=True)
        restored = restore_every_source(reference, folder, {run: str(session / "initial_state.json") for run, session in sessions.items()})
        rejected = test_rejected_checksum(reference, folder, jobs[0])
        # Recheck all originals, including the original reference files and checkpoint bytes.
        for path, expected in reference["source_sha256"].items():
            check_sha(PROJECT / path, expected)
        for job in reference["jobs"]:
            verify_source(job)
        require(current == fingerprint(reference), "Code or source fingerprint changed during testing")
        require(all(not any((production / "runs" / job["run_id"] / "sessions").iterdir())
                    and not any((production / "runs" / job["run_id"] / "checkpoints").iterdir())
                    for job in reference["jobs"]), "Production was touched during validation")
        hardware = available()
        for profile in PROFILES:
            preflight(profile, estimators, hardware)
        result = {"status": "READY", "verified_utc": now(), "validation_folder": str(folder),
                  "production_manifest_sha256": sha(production / "manifest.json"), "fingerprint": current,
                  "resource_estimate_sha256": sha(ROOT / "RESOURCE_ESTIMATE.json"), "source_restores": restored,
                  "source_files_rechecked": len(reference["source_sha256"]), "checkpoints_rehashed": 12,
                  "power_shell_queue": queue, "short_resume": comparisons, "checksum_rejection": rejected,
                  "production_sessions": 0, "production_transitions": 0, "validation_transitions": 9 * 4 * STRIDE,
                  "resources_at_handoff": hardware}
        write_json(ROOT / "READINESS.json", result, new=True)
        print(f"READY. Production was not started. Evidence: {ROOT / 'READINESS.json'}", flush=True)
    except BaseException as error:
        report = {"status": "FAIL", "utc": now(), "error": repr(error), "traceback": traceback.format_exc()}
        write_json(folder / "FAIL.json", report, new=True)
        print(f"Validation blocked: {folder / 'FAIL.json'}", flush=True)
        raise


if __name__ == "__main__":
    main()

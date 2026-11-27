"""Foreground sequential supervisor. One PowerShell window owns the entire queue."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

from campaign_io import (PROJECT, PYTHON, ROOT, append_json, file_lock, inside, learner_lock, now,
                         lock_status, read_json, request_stop, require, sha, stop_tokens, unique, write_json)
from checkpoint import latest_saved, validate_saved, verify_source
from hardware import preflight
from identity import check_ready, fingerprint
from plan import PRODUCTION, require_venv, validate_manifest


def event(supervisor, kind, **details):
    record = {"event": kind, "utc": now(), **details}
    append_json(supervisor / "campaign.jsonl", record)
    message = " ".join(f"{key}={value}" for key, value in details.items())
    print(f"{record['utc']} {kind} {message}", flush=True)


def new_session(campaign, job, acknowledged, checkpoint, supervisor=None):
    session = campaign / "runs" / job["run_id"] / "sessions" / unique()
    session.mkdir()
    write_json(session / "session.json",
               {"created_utc": now(), "run_id": job["run_id"], "supervisor": None if supervisor is None else str(supervisor),
                "checkpoint": None if checkpoint is None else str(checkpoint), "from_source": checkpoint is None,
                "acknowledged_stop_tokens": sorted(acknowledged)}, new=True)
    return session


def worker_command(campaign, job, session, checkpoint, restore_only=False):
    command = [str(PYTHON), "-B", "-u", str(ROOT / "learner.py"), "--campaign", str(campaign),
               "--run-id", job["run_id"], "--session", str(session)]
    command.extend(("--from-source",) if checkpoint is None else ("--checkpoint", str(checkpoint)))
    if restore_only:
        command.append("--restore-only")
    return command


def spawn(campaign, job, session, checkpoint, log, restore_only=False):
    cmd = worker_command(campaign, job, session, checkpoint, restore_only)
    launch = subprocess.Popen(cmd, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    write_json(session / "process.json", {"utc": now(), "spawn_pid": launch.pid, "command": cmd}, new=True)
    return launch


def record_exit(session, child, code):
    write_json(session / "process_exit.json", {"utc": now(), "spawn_pid": child.pid,
               "exit_code": code, "wait_returned": True}, new=True)


def verified_outcome(campaign, job, session, exit_code, manifest_hash, current, *, checkpoint=None):
    """Return the validated outcome from this session, including the actual waited exit."""
    result = read_json(session / "result.json")
    recorded_exit = read_json(session / "process_exit.json")
    spawned = read_json(session / "process.json")
    initialized = read_json(session / "initial_state.json")
    expected_state = "COMPLETE" if exit_code == 0 else "STOPPED"
    expected_reason = "complete" if exit_code == 0 else "safe_stop"
    folder = inside(result["checkpoint"], campaign / "runs" / job["run_id"] / "checkpoints")
    require(recorded_exit["wait_returned"] is True and recorded_exit["exit_code"] == exit_code
            and recorded_exit["spawn_pid"] == spawned["spawn_pid"] and result["pid"] == initialized["pid"]
            and result["state"] == expected_state and result["reason"] == expected_reason
            and result["timesteps"] == result["signatures"]["timesteps"]
            and (exit_code == 20 or result["timesteps"] == job["end_step"])
            and (checkpoint is None or checkpoint == folder),
            f"Exit/result mismatch for {job['run_id']} in {session}")
    marker = read_json(folder / "COMMITTED.json")
    require(marker["reason"] == expected_reason and marker["signatures"] == result["signatures"],
            f"Completion marker differs from session result: {folder}")
    validate_saved(campaign, job, folder, marker, manifest_hash, current)
    return result


def previously_verified(campaign, job, checkpoint, manifest_hash, current):
    sessions = campaign / "runs" / job["run_id"] / "sessions"
    for session in sorted(sessions.iterdir(), reverse=True):
        result_file, exit_file = (session / name for name in ("result.json", "process_exit.json"))
        if not result_file.exists() or not exit_file.exists():
            continue
        result = read_json(result_file)
        if result["state"] != "COMPLETE" or Path(result["checkpoint"]).resolve() != checkpoint:
            continue
        if read_json(exit_file)["exit_code"] == 0:
            verified_outcome(campaign, job, session, 0, manifest_hash, current, checkpoint=checkpoint)
            return session
    return None


def launch_and_wait(campaign, job, checkpoint, acknowledged, supervisor, signal_pending):
    """Synchronize a new stop token with the decision to admit another job."""
    with file_lock(campaign / "control/admission.lock", timeout=10):
        if signal_pending() or set(stop_tokens(campaign)) - acknowledged:
            return None, 20
        session = new_session(campaign, job, acknowledged, checkpoint, supervisor)
        with (session / "console.log").open("x", encoding="utf-8") as log:
            child = spawn(campaign, job, session, checkpoint, log)
    event(supervisor, "learner_started", run_id=job["run_id"], spawn_pid=child.pid,
          session=str(session), console_log=str(session / "console.log"))
    stop_sent = False
    while True:
        if signal_pending() and not stop_sent:
            token = request_stop(campaign, "Ctrl+C in the queue window")
            event(supervisor, "stop_requested", path=str(token))
            stop_sent = True
        try:
            code = child.wait(timeout=1)
            break
        except subprocess.TimeoutExpired:
            continue
    record_exit(session, child, code)
    event(supervisor, "learner_exited", run_id=job["run_id"], spawn_pid=child.pid, exit_code=code, session=str(session))
    # A redirector exit alone cannot certify the Python learner has released its lock.
    with learner_lock():
        pass
    return session, code


def run_jobs(campaign, manifest, manifest_hash, current, acknowledged, supervisor, measurements, signal_pending):
    for job in manifest["jobs"]:
        run_id = job["run_id"]
        if signal_pending() or set(stop_tokens(campaign)) - acknowledged:
            return 20
        checkpoint, marker, ignored = latest_saved(campaign, job)
        if ignored:
            event(supervisor, "ignored_uncommitted", run_id=run_id, entries=ignored)
        if checkpoint is None:
            verify_source(job)
        else:
            validate_saved(campaign, job, checkpoint, marker, manifest_hash, current)
            if marker["reason"] == "complete":
                verified = previously_verified(campaign, job, checkpoint, manifest_hash, current)
                if verified is not None:
                    event(supervisor, "skip_complete", run_id=run_id, step=job["end_step"], session=str(verified))
                    continue
                event(supervisor, "recover_terminal", run_id=run_id, checkpoint=str(checkpoint))
        resources, thresholds = preflight(job["profile"], measurements)
        event(supervisor, "preflight_pass", run_id=run_id, observed=resources, minimum=thresholds)
        session, code = launch_and_wait(campaign, job, checkpoint, acknowledged, supervisor, signal_pending)
        if session is None:
            return 20
        if code not in (0, 20):
            error = session / "error.json"
            detail = read_json(error)["error"] if error.exists() else "No controlled result from the learner"
            raise RuntimeError(f"{run_id} exited {code}: {detail}. See {session / 'console.log'}")
        result = verified_outcome(campaign, job, session, code, manifest_hash, current)
        event(supervisor, "verified_complete" if code == 0 else "verified_safe_stop", run_id=run_id,
              step=result["timesteps"], checkpoint=result["checkpoint"], session=str(session))
        if code == 20:
            return 20
    return 0


def supervise(campaign, manifest):
    interrupted = False

    def handle_signal(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handle_signal)

    supervisor = campaign / "supervisors" / unique()
    owner = {"campaign": str(campaign), "session": str(supervisor)}
    with file_lock(campaign / "supervisor.lock", owner):
        with learner_lock():
            pass
        supervisor.mkdir()
        manifest_hash = sha(campaign / "manifest.json")
        outcome = 1
        try:
            with file_lock(campaign / "control/admission.lock", timeout=10):
                acknowledged = set(stop_tokens(campaign))
            current = fingerprint(manifest)
            readiness = check_ready(campaign, manifest, current)
            estimates_path = ROOT / "RESOURCE_ESTIMATE.json"
            if readiness is not None:
                require(sha(estimates_path) == readiness["resource_estimate_sha256"], "Resource evidence has changed")
            measurements = read_json(estimates_path)
            event(supervisor, "queue_started", pid=os.getpid(), count=len(manifest["jobs"]), mode=manifest["mode"],
                  campaign_log=str(supervisor / "campaign.jsonl"))
            outcome = run_jobs(campaign, manifest, manifest_hash, current, acknowledged, supervisor, measurements,
                               lambda: interrupted)
            return outcome
        except Exception as error:
            failure = {"utc": now(), "error": repr(error), "traceback": traceback.format_exc()}
            write_json(supervisor / "error.json", failure, new=True)
            event(supervisor, "queue_error", error=failure["error"], report=str(supervisor / "error.json"))
            return 1
        finally:
            event(supervisor, "queue_finished", exit_code=outcome)
            write_json(supervisor / "finished.json", {"utc": now(), "exit_code": outcome}, new=True)


def status(campaign, manifest):
    supervisor = lock_status(campaign / "supervisor.lock")
    owner = lock_status(ROOT / "learner.lock")
    for job in manifest["jobs"]:
        run_id = job["run_id"]
        run = campaign / "runs" / run_id
        checkpoint, marker, ignored = latest_saved(campaign, job)
        saved = marker["signatures"]["timesteps"] if marker else job["source"]["weights_and_runtime_signatures"]["timesteps"]
        sessions = sorted((run / "sessions").iterdir())
        session = sessions[-1] if sessions else None
        live = owner.get("held") and owner.get("campaign") == str(campaign) and owner.get("run_id") == run_id
        label, last = "READY", saved
        if session is not None:
            snapshot = session / "status.json"
            old = read_json(snapshot) if snapshot.exists() else {}
            last = old.get("timesteps", saved)
            if live:
                label = old.get("state", "STARTING")
            elif old.get("state") == "FAILED":
                label = "FAILED"
            elif old.get("state") == "STOPPED":
                label = "STOPPED"
            else:
                exit_path = session / "process_exit.json"
                if marker and marker["reason"] == "complete" and exit_path.exists() and read_json(exit_path)["exit_code"] == 0:
                    label = "COMPLETE"
                else:
                    label = "INACTIVE"
        print(f"{run_id} {label} steps={last} committed={saved} source_only={marker is None} "
              f"learner_pid={owner.get('pid') if live else None} ignored={len(ignored)} "
              f"session={session or '-'} checkpoint={checkpoint or PROJECT / job['source']['checkpoint']}")
    logs = sorted((campaign / "supervisors").iterdir())
    print(f"supervisor_active={supervisor['held']} pid={supervisor.get('pid')} "
          f"log={logs[-1] / 'campaign.jsonl' if logs else '-'}")


def main():
    require_venv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "stop"))
    parser.add_argument("--validation-campaign", type=Path)
    args = parser.parse_args()
    campaign, manifest = validate_manifest(args.validation_campaign or PRODUCTION)
    if args.validation_campaign is not None:
        require(manifest["mode"] == "validation", "Expected a bounded validation campaign")
    if args.action == "run":
        return supervise(campaign, manifest)
    if args.action == "status":
        status(campaign, manifest)
    else:
        print(f"Stop requested: {request_stop(campaign, 'User stop command')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Sequential training controller with a persistent Windows background launcher."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from pcgrl_config import BUDGET, CAMPAIGN, SEEDS, create_run, fingerprint, validate_run
from pcgrl_runtime_io import (
    GIB, ROOT, WORK, TrainingLock, now, read_json, request_stop, sha,
    stop_tokens, system, terminate_owned_tree, unique, write_json,
)

PYTHON = WORK / ".venv/Scripts/python.exe"
SUPERVISOR_LOCK = ".supervisor.lock"


def cuda_free():
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, encoding="utf-8", timeout=10, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if query.returncode == 0:
        return int(query.stdout.splitlines()[0].strip()) * 1024 ** 2
    # On this Windows host NVML can be unavailable outside the interactive
    # session, even though the CUDA runtime works. Query the training venv.
    fallback = subprocess.run([str(PYTHON), "-B", "-c",
        "import torch; print(torch.cuda.mem_get_info()[0])"],
        cwd=WORK, capture_output=True, encoding="utf-8", timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    print(f"NVML unavailable ({query.stdout.strip()}); verified free VRAM via CUDA runtime", flush=True)
    return int(fallback.stdout.strip())


def resources():
    counters = system()
    return {"available_ram": counters["physical_available"],
            "commit_headroom": counters["commit_limit"] - counters["commit_total"],
            "cuda_free": cuda_free(), "disk_free": shutil.disk_usage(ROOT).free}


def new_session(run, checkpoint, acknowledged):
    session = run / "sessions" / unique()
    session.mkdir()
    write_json(session / "session.json", {"created_utc": now(), "resume": None if checkpoint is None else str(checkpoint),
               "acknowledged_stop_tokens": sorted(acknowledged)}, exclusive=True)
    return session


def launch(run, checkpoint=None, limit=None, acknowledged=None, stop_after_first_update=False):
    run, record = validate_run(run)
    controls = (run / "control", Path(record["campaign"]) / "control")
    if acknowledged is None:
        acknowledged = stop_tokens(controls)
    session = new_session(run, checkpoint, acknowledged)
    command = [str(PYTHON), "-B", "-u", str(ROOT / "train_run.py"),
               "--run", str(run), "--session", str(session)]
    if checkpoint is not None:
        command.extend(("--resume", str(checkpoint)))
    if limit is not None:
        command.extend(("--validation-limit", str(limit)))
    sent_stop = False
    emergency = None
    with (session / "console.log").open("x", encoding="utf-8") as output:
        with subprocess.Popen(command, cwd=WORK, stdin=subprocess.DEVNULL, stdout=output,
                              stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW) as child:
            write_json(session / "process.json", {"spawn_pid": child.pid, "command": command, "created_utc": now()}, exclusive=True)
            while child.poll() is None:
                if stop_after_first_update and not sent_stop:
                    state = read_snapshot(session / "status.json")
                    if state.get("timesteps", 0) >= 6400:
                        request_stop(run / "control", "Validation stop after first full update")
                        sent_stop = True
                counters = system()
                if counters["physical_available"] < .5 * GIB or counters["commit_limit"] - counters["commit_total"] < 1.5 * GIB:
                    emergency = "External guard reached minimum RAM or commit headroom"
                    if child.poll() is None:
                        terminate_owned_tree(child.pid)
                    break
                try:
                    time.sleep(.15 if stop_after_first_update else 2)
                except KeyboardInterrupt:
                    if not sent_stop:
                        request_stop(run / "control", "Supervisor Ctrl+C")
                        sent_stop = True
            child.wait()
    write_json(session / "supervisor.json", {"exit_code": child.returncode, "emergency": emergency,
               "ended_utc": now(), "sent_stop": sent_stop}, exclusive=True)
    print(f"{run.name} exit={child.returncode} session={session}", flush=True)
    return child.returncode, session


def read_snapshot(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def latest_checkpoint(run):
    markers = []
    for path in (run / "checkpoints").glob("*/COMMITTED.json"):
        marker = read_snapshot(path)
        # A power cut can leave a truncated final marker. No readable commit means no checkpoint.
        if not marker:
            continue
        markers.append((marker["signatures"]["timesteps"], marker["created_utc"], path.parent, marker))
    if not markers:
        return None, None
    _, _, folder, marker = max(markers)
    return folder, marker


def campaign_runs():
    manifest = read_json(CAMPAIGN / "campaign.json")
    paths = [CAMPAIGN / f"wide_seed_{seed}" for seed in SEEDS]
    if [str(path) for path in paths] != manifest["runs"]:
        raise RuntimeError("Unexpected campaign manifest")
    return paths


def check_ready():
    record = read_json(ROOT / "READINESS.json")
    if record["status"] != "PASS" or record["fingerprint"] != fingerprint() or record["launcher_sha256"] != sha(Path(__file__)):
        raise RuntimeError("Production source differs from the passing validation")
    return record


def prepare():
    check_ready()
    CAMPAIGN.mkdir(parents=True)
    (CAMPAIGN / "control").mkdir()
    (CAMPAIGN / "supervisors").mkdir()
    runs = [str(create_run(CAMPAIGN / f"wide_seed_{seed}", seed, CAMPAIGN)) for seed in SEEDS]
    write_json(CAMPAIGN / "campaign.json", {"created_utc": now(), "runs": runs, "total_budget": BUDGET * len(SEEDS)},
               exclusive=True)
    print(CAMPAIGN)


def supervise(mode, session):
    session = Path(session).resolve()
    session.relative_to(CAMPAIGN / "supervisors")
    try:
        with TrainingLock(SUPERVISOR_LOCK):
            write_json(session / "owner.json", {"pid": os.getpid(), "started_utc": now()}, exclusive=True)
            # If a previous supervisor died but its learner is still alive, refuse to open another learner.
            with TrainingLock():
                pass
            readiness = check_ready()
            acknowledged = set(read_json(session / "request.json")["acknowledged_stop_tokens"])
            runs = campaign_runs()
            if mode == "start" and any(any((run / "sessions").iterdir()) for run in runs):
                raise RuntimeError("Campaign already has sessions. Use resume.")
            for run in runs:
                if set(stop_tokens([CAMPAIGN / "control"])) - acknowledged:
                    return 20
                checkpoint, marker = latest_checkpoint(run)
                if marker is not None and marker["reason"] == "complete":
                    continue
                available = resources()
                print(f"Preflight {run.name}: {available}", flush=True)
                for key, required in readiness["preflight_minimum_bytes"].items():
                    if available[key] < required:
                        raise RuntimeError(f"Insufficient {key}: {available[key]} bytes available, {required} required")
                # Only this campaign's committed checkpoint can be loaded; otherwise start at zero.
                code, _ = launch(run, checkpoint=checkpoint, acknowledged=acknowledged | set(stop_tokens([run / "control"])))
                if code != 0:
                    return code
            return 0
    except Exception as error:
        write_json(session / "error.json", {"utc": now(), "error": repr(error),
                   "traceback": traceback.format_exc()}, exclusive=True)
        traceback.print_exc()
        return 1


def start_background(mode):
    check_ready()
    campaign_runs()
    # The child takes its own lock again, covering concurrent requests after this probe.
    with TrainingLock(SUPERVISOR_LOCK), TrainingLock():
        session = CAMPAIGN / "supervisors" / unique()
        session.mkdir()
        write_json(session / "request.json", {"mode": mode, "requested_utc": now(),
                   "acknowledged_stop_tokens": stop_tokens([CAMPAIGN / "control"])}, exclusive=True)
    with (session / "supervisor.log").open("x", encoding="utf-8") as output:
        child = subprocess.Popen([str(PYTHON), "-B", "-u", str(Path(__file__)), "_supervise",
                                  "--mode", mode, "--session", str(session)],
                                 cwd=WORK, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    write_json(session / "spawn.json", {"spawn_pid": child.pid, "created_utc": now()}, exclusive=True)
    for _ in range(40):
        owner = read_snapshot(session / "owner.json")
        if owner:
            print(f"Supervisor PID {owner['pid']}, log {session / 'supervisor.log'}")
            return 0
        if child.poll() is not None:
            break
        time.sleep(.25)
    raise RuntimeError(f"Supervisor startup unconfirmed. See {session / 'supervisor.log'}")


def lock_owner(name):
    try:
        with TrainingLock(name):
            return None
    except RuntimeError as error:
        if "TRAINING_LOCK_BUSY" not in str(error):
            raise
        # The first byte is locked. Read only the owner record after it.
        # This also works when Windows hides processes in another session.
        try:
            with (ROOT / name).open("rb", buffering=0) as stream:
                stream.seek(1)
                return json.load(stream)["pid"]
        except (OSError, ValueError, KeyError):
            return None


def status():
    supervisor_pid = lock_owner(SUPERVISOR_LOCK)
    learner_pid = lock_owner(".training.lock")
    for run in campaign_runs():
        sessions = sorted((run / "sessions").iterdir())
        checkpoint, marker = latest_checkpoint(run)
        committed = marker["signatures"]["timesteps"] if marker else 0
        if not sessions:
            print(f"{run.name} QUEUED committed={committed}")
            continue
        session = sessions[-1]
        current = read_snapshot(session / "status.json")
        initial = read_snapshot(session / "initial_state.json")
        spawn = read_snapshot(session / "process.json")
        pid = initial.get("pid", spawn.get("spawn_pid"))
        live = pid is not None and pid == learner_pid
        if marker and marker["reason"] == "complete":
            label = "COMPLETE"
        elif live:
            label = current.get("state", "STARTING")
        else:
            label = current.get("state") if current.get("state") in ("STOPPED", "FAILED") else "INACTIVE"
        print(f"{run.name} {label} steps={current.get('timesteps', committed)} "
              f"committed={committed} learner_pid={pid if live else None} session={session}")
    supervisors = sorted((CAMPAIGN / "supervisors").iterdir())
    if supervisors:
        session = supervisors[-1]
        owner = read_snapshot(session / "owner.json").get("pid")
        print(f"supervisor_active={owner is not None and owner == supervisor_pid} pid={owner} log={session / 'supervisor.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "start", "resume", "stop", "status"):
        commands.add_parser(name)
    internal = commands.add_parser("_supervise")
    internal.add_argument("--mode", choices=("start", "resume"), required=True)
    internal.add_argument("--session", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command in ("start", "resume"):
        return start_background(args.command)
    elif args.command == "stop":
        campaign_runs()
        print(request_stop(CAMPAIGN / "control"))
    elif args.command == "status":
        status()
    else:
        code = supervise(args.mode, args.session)
        write_json(Path(args.session) / "finished.json", {"exit_code": code, "utc": now()}, exclusive=True)
        return code
    return 0


if __name__ == "__main__":
    sys.exit(main())

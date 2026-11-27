"""Windows I/O and locks for the continuation campaign."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
PYTHON = PROJECT / ".venv/Scripts/python.exe"
GIB = 1024 ** 3
sys.dont_write_bytecode = True

LEGACY_LOCKS = (
    PROJECT / "main_training/.training.lock",
    PROJECT / "main_training_wide_cnn2/.training.lock",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def unique():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:10]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inside(path, directory):
    resolved = Path(path).resolve()
    require(resolved.is_relative_to(Path(directory).resolve()), f"Path outside allowed folder: {resolved}")
    return resolved


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_json(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def retry_windows_lock(operation):
    for attempt in range(20):
        try:
            return operation()
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 19:
                raise
            time.sleep(.05)


def write_json(path, data, *, new=False):
    path = inside(path, ROOT)
    temporary = path.with_name(f".{path.name}.{unique()}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    retry_windows_lock(lambda: (os.rename if new else os.replace)(temporary, path))


def append_json(path, record):
    with inside(path, ROOT).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


class LockBusy(RuntimeError):
    pass


@contextmanager
def file_lock(path, owner=None, *, read_only=False, timeout=0):
    path = Path(path)
    if read_only:
        # Use the same byte range as the original learners without writing their files.
        stream = path.open("rb", buffering=0)
    else:
        path = inside(path, ROOT)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_BINARY)
        stream = os.fdopen(fd, "r+b", buffering=0)
    with stream:
        deadline = time.monotonic() + timeout
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise LockBusy(f"LOCK_BUSY: {path}") from error
                time.sleep(.05)
        try:
            if owner is not None:
                require(not read_only, "Cannot write owner to a legacy lock")
                stream.seek(0)
                stream.write(b"\0")
                stream.write(json.dumps({"pid": os.getpid(), "utc": now(), **owner}).encode())
                stream.truncate()
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def lock_status(path):
    try:
        with file_lock(path):
            return {"held": False}
    except LockBusy:
        try:
            with Path(path).open("rb", buffering=0) as stream:
                stream.seek(1)
                return {"held": True, **json.load(stream)}
        except (OSError, ValueError):
            return {"held": True}


@contextmanager
def learner_lock(owner=None):
    with ExitStack() as locks:
        locks.enter_context(file_lock(ROOT / "learner.lock", owner))
        for path in LEGACY_LOCKS:
            locks.enter_context(file_lock(path, read_only=True))
        yield


def stop_tokens(campaign):
    return sorted(path.name for path in (campaign / "control").glob("STOP_*.json"))


def request_stop(campaign, reason):
    with file_lock(campaign / "control/admission.lock", timeout=10):
        path = campaign / "control" / f"STOP_{unique()}.json"
        write_json(path, {"utc": now(), "reason": reason}, new=True)
    return path

"""Learner subprocess. Acquire the learner lock before importing CUDA."""
import argparse
import os
import sys
import traceback

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from pcgrl_config import fingerprint, validate_run
from pcgrl_runtime_io import ROOT, TrainingLock, contained, now, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args()
    folder, metadata = validate_run(args.run)
    session = contained(args.session, folder / "sessions")
    try:
        with TrainingLock():
            if not metadata["validation"] and fingerprint() != read_json(ROOT / "READINESS.json")["fingerprint"]:
                raise RuntimeError("Production source differs from validation")
            from pcgrl_engine import run
            return run(folder, metadata, session, args.resume, args.validation_limit)
    except Exception as error:
        write_json(session / "error.json", {"utc": now(), "error": repr(error),
                   "traceback": traceback.format_exc()}, exclusive=True)
        write_json(session / "status.json", {"state": "FAILED", "utc": now(), "error": repr(error)})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

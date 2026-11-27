"""Exercise the evaluation commit boundary with a copy of one real episode."""
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from provenance import HERE, read_json, require, sha
from evaluate import committed, imports, publish, utc
from audit_pcgrl import write_json


def main():
    imports()
    manifest = read_json(HERE / "manifest.json")
    digest = sha(HERE / "manifest.json")
    item = manifest["new_models"][0]
    job = next(j for j in manifest["new_episodes"] if j["profile"] == item["profile"] and
               manifest["cases"][j["case"]]["seed"] == item["seed"])
    case = manifest["cases"][job["case"]]
    live, marker, _ = committed(HERE, job, case, item, digest)
    with TemporaryDirectory(prefix="resume_probe_", dir=HERE) as tmp:
        out = Path(tmp)
        staged = out / "pending/incomplete_episode"
        staged.mkdir(parents=True)
        (staged / "result.json").write_bytes(b'{"partial":')
        require(committed(out, job, case, item, digest) is None, "Pending file was mistaken for a committed episode")

        staged_good = out / "pending/complete_episode"
        copytree(live, staged_good)
        dest = out / "episodes" / job["profile"] / job["episode_id"]
        dest.parent.mkdir(parents=True)
        publish(staged_good, dest)
        verified, verified_marker, _ = committed(out, job, case, item, digest)
        require(verified == dest and verified_marker == marker and not staged_good.exists(), "Committed result not reusable")

        path = dest / "trace.npz"
        with path.open("ab") as stream:
            stream.write(b"corrupt")
        try:
            committed(out, job, case, item, digest)
        except RuntimeError as error:
            require("SHA-256 differs" in str(error), f"Wrong failure: {error}")
        else:
            raise RuntimeError("Corrupted published episode was accepted")
    write_json(HERE / "resume_check.json", {"status": "PASS", "manifest_sha256": digest, "utc": utc(),
               "episode_key": f"{job['profile']}/{job['episode_id']}", "valid_atomic_commit_reused": True,
               "uncommitted_staging_not_visible": True, "corrupt_payload_rejected": True,
               "scope": "Isolated copy of an existing episode; no interruption or regeneration of the main evaluation."})
    print("RESUME CHECK PASS", flush=True)


if __name__ == "__main__":
    main()

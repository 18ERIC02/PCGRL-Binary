"""Package reports, source snapshots, statistical tables and example replays."""
from collections import Counter
import hashlib
from pathlib import PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from provenance import HERE, PROJECT, check_sha, read_csv, read_json, require, sha
from audit_pcgrl import write_json


DELIVERABLES = (
    "BAO_CAO_KET_QUA.md", "BANG_DAY_DU.md", "CHAY_LAI.md", "QUY_TAC_CHON_DEMO.md",
    "episodes_recomputed.csv", "episode_hashes.csv", "metric_disagreements.csv", "policy_spot_checks.csv",
    "summary.csv", "per_seed.csv", "paired_episodes.csv", "paired_summary.csv", "paired_per_seed.csv",
    "manifest.json", "preflight.json", "smoke.json", "evaluation_status.json", "resume_check.json", "audit.json",
    "smoke.log", "audit.log", "evaluation.log", "resume_check.log",
)
TABLE_COUNTS = {"episodes_recomputed.csv": 18480, "episode_hashes.csv": 18480, "summary.csv": 154, "per_seed.csv": 462,
                "paired_episodes.csv": 14520, "paired_summary.csv": 121, "paired_per_seed.csv": 363}
EXTRA_EVIDENCE = (
    "reproduction_binary/protocol_lock/final_evaluation_manifest.csv",
    "analysis_results_20261113_135458/crosscheck_diameter.py",
    "analysis_results_20261113_135458/HASH_GOI_BAO_CAO.json",
    "evaluation_wide_cnn2_20261114_180232/bundle_sha256.json",
)


def verify_tables(audit):
    for name, count in TABLE_COUNTS.items():
        require(len(read_csv(HERE / name)) == count, f"Package table size differs: {name}")
    check_sha(HERE / "episodes_recomputed.csv", audit["recomputed_csv_sha256"])
    check_sha(HERE / "episode_hashes.csv", audit["episode_hash_catalog_sha256"])
    require(len(read_csv(HERE / "metric_disagreements.csv")) == sum(audit["label_changes"].values()), "Label flips differ")
    require(len(read_csv(HERE / "policy_spot_checks.csv")) == audit["uncached_policy_action_spot_checks"], "Probe count differs")
    for row in read_csv(HERE / "paired_summary.csv"):
        require(sum(int(row[k]) for k in ("both_success", "left_only", "right_only", "both_failure")) == 120,
                f"Broken pair row: {row}")
    for row in read_csv(HERE / "summary.csv"):
        require(sum(int(row[f"seed_{s}_success_count"]) for s in (42, 1042, 2042)) == int(row["success_count"]),
                f"Broken per-seed totals: {row}")


def verify_demo():
    import numpy as np
    from PIL import Image

    index = read_csv(HERE / "demo/selection.csv")
    status = read_json(HERE / "demo/selection_status.json")
    sizes = Counter(row["group"] for row in index)
    require(len(index) == status["replay_files"] and sizes == {group: 4 for group in status["selected"]}, "Broken demo selection")
    for row in index:
        path = HERE / "demo" / row["trace"]
        check_sha(path, row["replay_sha256"])
        metadata = read_json(path.with_suffix(".json"))
        require(metadata["replay_sha256"] == row["replay_sha256"], f"Wrong demo metadata: {path}")
        with np.load(path, allow_pickle=False) as replay:
            n = int(row["steps"])
            require(replay["maps"].shape == (n+1, 14, 14) and len(replay["actions"]) == n
                    and np.array_equal(replay["maps"][0], replay["initial"]) and np.array_equal(replay["maps"][-1], replay["final"])
                    and bool(replay["terminated"][-1]) and not bool(replay["truncated"][-1]), f"Broken demo replay: {path}")
    figures = sorted((HERE / "plots").glob("*.png"))
    require(len(figures) == 4, "Missing result figures")
    for png in [*figures, *(HERE / "demo" / f"{group}.png" for group in sizes)]:
        with Image.open(png) as image:
            dimensions = image.size
            image.verify()
        require(all(d > 0 for d in dimensions), f"Empty figure: {png}")


def archive_files(manifest):
    keep = {name: HERE / name for name in DELIVERABLES}
    for path in (*HERE.glob("*.py"), *(HERE / "plots").glob("*.png"), *(HERE / "demo").glob("*"), *HERE.glob("eval_*.log")):
        if path.is_file():
            keep[path.relative_to(HERE).as_posix()] = path
    for name, digest in manifest["source_sha256"].items():
        if PurePosixPath(name).name not in {"model.zip", "runtime.pkl"}:
            path = PROJECT / name
            check_sha(path, digest)
            keep[f"source_evidence/{name}"] = path
    keep.update({f"source_evidence/{name}": PROJECT / name for name in EXTRA_EVIDENCE})
    return keep


def verify_zip(path, expected):
    with ZipFile(path) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())) == len(expected) + 1
                and set(archive.namelist()) == set(expected) | {"bundle_sha256.json"}
                and archive.testzip() is None, "Corrupt or duplicate ZIP entries")
        for name, digest in expected.items():
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"ZIP checksum mismatch: {name}")
    return len(expected) + 1


def main():
    manifest, audit = (read_json(HERE / name) for name in ("manifest.json", "audit.json"))
    require(audit["status"] == "PASS" and audit["manifest_sha256"] == sha(HERE / "manifest.json"), "Packaging requires a matching PASS")
    verify_tables(audit)
    verify_demo()
    paths = archive_files(manifest)
    digests = {name: sha(path) for name, path in sorted(paths.items())}
    write_json(HERE / "bundle_sha256.json", digests)
    final = HERE / "BAO_CAO_PCGRL_40M.zip"
    with NamedTemporaryFile(dir=HERE, prefix="bundle_", suffix=".tmp", delete=False) as file:
        stage = HERE / file.name
    try:
        with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(paths.items()):
                archive.write(path, name)
            archive.write(HERE / "bundle_sha256.json", "bundle_sha256.json")
        entries = verify_zip(stage, digests)
        stage.replace(final)
    finally:
        stage.unlink(missing_ok=True)
    write_json(HERE / "delivery_check.json", {"status": "PASS", "zip": final.name, "zip_sha256": sha(final),
               "zip_bytes": final.stat().st_size, "entries": entries, "tables": TABLE_COUNTS,
               "scope": "CRC and SHA-256 for ZIP, table counts, figures and replay NPZ endpoints. Full traces and model payloads stay in the project."})
    print(f"PACKAGED {final.name} ({entries} entries, {final.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()

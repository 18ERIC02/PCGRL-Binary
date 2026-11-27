"""Build runtime fingerprints without importing the learner or touching GPU."""
from pathlib import Path

from campaign_io import PROJECT, ROOT, read_json, require, sha
from plan import check_sha, library_identity, relative


def fingerprint(manifest):
    require(library_identity() == {key: manifest[key] for key in ("python", "versions")},
            "The original interpreter/package versions are required")
    depends = {"main_training_wide_cnn2/pcgrl_checkpoint.py", "main_training_wide_cnn2/pcgrl_runtime_io.py",
               "main_training_wide_cnn2/pcgrl_config.py", "main_training_wide_cnn2/wide_cnn2.py",
               "main_training_wide_cnn2/pcgrl_development.py", "hardware_benchmark/resources.py"}
    depends.update(name for name in manifest["source_sha256"] if name.startswith("reproduction_binary/"))
    files = {}
    for name in sorted(depends):
        path = PROJECT / name
        expected = manifest["source_sha256"].get(name)
        files[name] = check_sha(path, expected) if expected is not None else sha(path)
    for path in (*ROOT.glob("*.py"), *ROOT.glob("*.ps1")):
        files[relative(path)] = sha(path)
    return {"files": files, **library_identity()}


def check_ready(campaign, manifest, current):
    if manifest["mode"] != "production":
        return None
    record = read_json(ROOT / "READINESS.json")
    require(record["status"] == "READY" and record["fingerprint"] == current
            and record["production_manifest_sha256"] == sha(campaign / "manifest.json"),
            "Production manifest or verified code has changed")
    return record

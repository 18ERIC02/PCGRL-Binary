"""Floyd–Warshall cross-check of the pool and every label disagreement."""
import argparse
from pathlib import Path

import numpy as np

from audit_pcgrl import array_hash, read_csv, write_json


def stats(array):
    coordinates = np.argwhere(array == 0).astype(np.int16)
    count = len(coordinates)
    if count == 0:
        return 0, 0
    sentinel = 1024
    adjacent = np.abs(coordinates[:, None, :] - coordinates[None, :, :]).sum(axis=2) == 1
    distance = np.where(adjacent, 1, sentinel).astype(np.int16)
    np.fill_diagonal(distance, 0)
    for via in range(count):
        np.minimum(distance, distance[:, via, None] + distance[None, via, :], out=distance)
    reachable = distance < sentinel
    regions = int(np.count_nonzero(np.argmax(reachable, axis=1) == np.arange(count)))
    return regions, int(distance[reachable].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    project, out = args.project.resolve(), args.out.resolve()
    if out.parent != project or not out.name.startswith("analysis_results_"):
        parser.error("--out must be an analysis_results_* directory directly under --project")
    rows = read_csv(out / "EPISODES_TINH_LAI.csv")
    first_by_input = {}
    for row in rows:
        first_by_input.setdefault((row["seed"], row["map_id"]), row)
    flips = [row for row in rows if row["success"] != row["exact_success"]]
    jobs = [(row, "initial") for row in first_by_input.values()]
    jobs.extend((row, endpoint) for row in flips for endpoint in ("initial", "final"))
    cache, errors = {}, []
    for row, endpoint in jobs:
        path = project / "evaluation_10m_20m_v1/episodes" / row["episode_id"] / "trace.npz"
        with np.load(path, allow_pickle=False) as data:
            array = data[endpoint]
        key = array_hash(array)
        if key not in cache:
            cache[key] = stats(array)
        expected = int(row[f"{endpoint}_regions"]), int(row[f"{endpoint}_exact"])
        if cache[key] != expected:
            errors.append(dict(episode_id=row["episode_id"], endpoint=endpoint, expected=expected, computed=cache[key]))
    write_json(out / "DOI_CHIEU_FLOYD_WARSHALL.json", dict(
        status="PASS" if not errors else "FAIL", endpoint_checks=len(jobs), pool_inputs=len(first_by_input),
        disagreement_episodes=len(flips), distinct_maps=len(cache), issues=errors))
    print(f"Floyd-Warshall: {len(jobs)} endpoints, {len(cache)} distinct maps, {len(errors)} discrepancies")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

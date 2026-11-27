"""Display saved PCGRL frames without loading an environment or checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def action_label(rep, action):
    if rep == "wide":
        y, x = divmod(action // 2, 14)
        return f"write tile={action % 2} y={y} x={x}"
    if rep == "narrow":
        return ("skip", "write=0", "write=1")[action]
    return ("left", "right", "up", "down", "write=0", "write=1")[action]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--frame", type=int, help="Saved frame index. -1 is terminal.")
    select.add_argument("--every", type=int, help="Print frame 0, every N steps, and the terminal frame.")
    args = parser.parse_args()
    metadata = json.loads(args.trace.with_suffix(".json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.trace.read_bytes()).hexdigest() != metadata["replay_sha256"]:
        parser.error("Replay SHA-256 differs from metadata")
    with np.load(args.trace, allow_pickle=False) as saved:
        n = len(saved["actions"])
        if args.every is not None:
            if args.every < 1:
                parser.error("--every must be positive")
            indices = [*range(0, n, args.every), n]
        else:
            i = 0 if args.frame is None else args.frame
            if not -1 <= i <= n:
                parser.error(f"--frame must be -1 or in [0, {n}]")
            indices = [n if i == -1 else i]
        for i in indices:
            x, y = saved["cursors_xy"][i]
            chars = np.where(saved["maps"][i] == 1, "#", ".")
            if x >= 0 and y >= 0:
                chars[y, x] = "@"
            print(f"{metadata['profile']} seed={metadata['seed']} map={metadata['map_id']} budget={metadata['budget_pct']}% frame={i}/{n}")
            print("\n".join("".join(line) for line in chars))
            def value(key):
                return saved[key][i].item()
            print(f"regions={value('regions')} upstream={value('path_upstream')} (gain={value('gain_upstream'):+d}) "
                  f"BFS={value('diameter_bfs')} (gain={value('gain_bfs'):+d}) edits={value('cumulative_edits')} "
                  f"reward={value('cumulative_reward'):g} upstream_goal={value('upstream_goal')} bfs_goal={value('bfs_goal')}")
            if i:
                action = int(saved["actions"][i-1])
                print(f"Applied action {action} ({action_label(metadata['rep'], action)}), reward={saved['rewards'][i-1]:g}")
            print(f"End: {metadata['stop_reasons']}\n" if i == n else "")


if __name__ == "__main__":
    main()

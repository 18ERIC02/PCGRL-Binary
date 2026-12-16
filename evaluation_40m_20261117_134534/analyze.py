"""Summarize the audited episodes and their fixed paired comparisons."""
from collections import Counter, defaultdict
from statistics import fmean, pstdev
import os

from provenance import (HERE, BUDGETS, EARLY, MIDDLE, FINAL, PROFILE, SEEDS,
                        index, read_csv, read_json, require, sha)
from audit_pcgrl import write_csv, write_json


NAMES = {"narrow_cnn2": "Narrow - CNN", "turtle_cnn2": "Turtle - CNN",
         "wide_fullyconv2": "Wide - FullyConv", "wide_cnn2": "Wide - CNN"}
STEPS = {0: "Random", EARLY: "10,24 triệu", MIDDLE: "20,48 triệu", FINAL: "40,96 triệu"}
METRICS = ("final_regions", "path_delta", "exact_delta", "successful_edits", "steps", "reward_sum",
           "hamming_fraction", "unique_edited_fraction")
FLAGS = ("goal_reached", "edit_cap_reached", "iteration_cap_reached")
PAIRS = ("both_success", "left_only", "right_only", "both_failure")
KEY = ("profile", "checkpoint_step", "seed", "budget_pct", "map_id")


def episodes():
    audit = read_json(HERE / "audit.json")
    require(audit["status"] == "PASS" and audit["manifest_sha256"] == sha(HERE / "manifest.json"),
            "Summary requires the audit to pass for this manifest")
    csv = HERE / "episodes_recomputed.csv"
    require(audit["recomputed_csv_sha256"] == sha(csv), "Audited CSV differs")
    rows = read_csv(csv)
    for row in rows:
        for key in (*KEY[1:], "success", "exact_success", "connected", "max_changes", "max_iterations",
                    "final_regions", "path_delta", "exact_delta", "successful_edits", "steps"):
            row[key] = int(row[key])
        for key in ("reward_sum", "hamming_fraction", "unique_edited_fraction"):
            row[key] = float(row[key])
        for key in FLAGS:
            require(row[key] in {"True", "False"}, f"Unexpected flag: {row['episode_key']}/{key}")
            row[key] = row[key] == "True"
    require(len(index(rows, KEY)) == sum(audit["episode_counts"].values()) == 18480, "Episode rows differ from audit")
    return rows


def aggregate(rows):
    n = len(rows)
    return {
        "n": n,
        "success_count": sum(r["success"] for r in rows),
        "success_pct": 100 * fmean(r["success"] for r in rows),
        "exact_success_count": sum(r["exact_success"] for r in rows),
        "exact_success_pct": 100 * fmean(r["exact_success"] for r in rows),
        "connected_count": sum(r["connected"] for r in rows),
        "connected_pct": 100 * fmean(r["connected"] for r in rows),
        "upstream_only_count": sum(r["success"] > r["exact_success"] for r in rows),
        "exact_only_count": sum(r["success"] < r["exact_success"] for r in rows),
        "zero_edit_count": sum(r["successful_edits"] == 0 for r in rows),
        **{f"{key}_count": sum(r[key] for r in rows) for key in FLAGS},
        **{f"mean_{key}": fmean(r[key] for r in rows) for key in METRICS},
    }


def all_summaries(rows):
    splits = defaultdict(list)
    for row in rows:
        splits[tuple(row[k] for k in ("profile", "checkpoint_step", "budget_pct", "seed"))].append(row)
    by_seed, pooled = [], []
    for profile in PROFILE:
        steps = (MIDDLE, FINAL) if profile == "wide_cnn2" else (0, EARLY, MIDDLE, FINAL)
        for step in steps:
            for budget in BUDGETS:
                group = {s: splits.pop((profile, step, budget, s)) for s in SEEDS}
                identity = {"profile": profile, "checkpoint_step": step, "budget_pct": budget}
                summaries = []
                for s, split in group.items():
                    require(len(split) == 40, f"Expected 40 episodes: {identity}/{s}")
                    summaries.append({**identity, "seed": s, **aggregate(split)})
                combined = aggregate([r for split in group.values() for r in split])
                by_seed.extend(summaries)
                fields = ("success_pct", "exact_success_pct", "connected_pct", *(f"mean_{m}" for m in METRICS))
                pooled.append({**identity, **combined,
                               **{f"seed_{r['seed']}_success_count": r["success_count"] for r in summaries},
                               **{f"seed_sd_{f}": pstdev(r[f] for r in summaries) for f in fields}})
    require(not splits and len(by_seed) == 462 and len(pooled) == 154, "Incomplete summary design")
    return by_seed, pooled


def pair_class(left, right):
    return {(1, 1): "both_success", (1, 0): "left_only", (0, 1): "right_only", (0, 0): "both_failure"}[left, right]


def pair_counts(rows, field):
    counts = Counter(r[field] for r in rows)
    require(not counts.keys() - set(PAIRS), "Unexpected pair classification")
    return dict((key, counts[key]) for key in PAIRS)


def pair_summary(rows):
    n = len(rows)
    goals, exact = (pair_counts(rows, key) for key in ("upstream_pair", "bfs_pair"))
    return {"n": n, **goals, "delta_pp": 100 * (goals["right_only"] - goals["left_only"]) / n,
            **{f"bfs_{name}": value for name, value in exact.items()},
            "bfs_delta_pp": 100 * (exact["right_only"] - exact["left_only"]) / n,
            **{f"mean_delta_{key}": fmean(r[f"delta_{key}"] for r in rows) for key in ("connected", *METRICS)}}


def comparisons(rows):
    table = index(rows, KEY)
    specs = [("20m_to_40m", p, MIDDLE, p, FINAL) for p in PROFILE]
    for p in PROFILE:
        if p != "wide_cnn2":
            specs.extend((("10m_to_20m", p, EARLY, p, MIDDLE), ("10m_to_40m", p, EARLY, p, FINAL)))
    specs.append(("wide_at_40m", "wide_fullyconv2", FINAL, "wide_cnn2", FINAL))
    details, by_seed, pooled = [], [], []
    for tag, p, t, q, u in specs:
        for budget in BUDGETS:
            identity = {"comparison": tag, "left_profile": p, "left_step": t, "right_profile": q,
                        "right_step": u, "budget_pct": budget}
            budget_rows = []
            for seed in SEEDS:
                seed_rows = []
                for map_id in range(40):
                    left, right = table[p, t, seed, budget, map_id], table[q, u, seed, budget, map_id]
                    shared = ("initial_map_sha", "action_seed", "trajectory_seed", "max_changes", "max_iterations")
                    require(all(left[k] == right[k] for k in shared), f"Unmatched episode: {identity}/{seed}/{map_id}")
                    seed_rows.append({**identity, "seed": seed, "map_id": map_id, **{key: left[key] for key in shared},
                                      "left_episode": left["episode_key"], "right_episode": right["episode_key"],
                                      "upstream_pair": pair_class(left["success"], right["success"]),
                                      "bfs_pair": pair_class(left["exact_success"], right["exact_success"]),
                                      **{f"delta_{m}": right[m] - left[m] for m in ("connected", *METRICS)}})
                by_seed.append({**identity, "seed": seed, **pair_summary(seed_rows)})
                budget_rows.extend(seed_rows)
            details.extend(budget_rows)
            pooled.append({**identity, **pair_summary(budget_rows)})
    require(len(details) == 14520 and len(pooled) == 121 and len(by_seed) == 363, "Incomplete paired design")
    return details, by_seed, pooled


def plot(summary, by_seed, paired):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plots = HERE / "plots"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#26364c", "axes.edgecolor": "#a6b2c2",
                         "text.color": "#192a42", "savefig.facecolor": "white"})
    table = index(summary, ("profile", "checkpoint_step", "budget_pct"))
    seeds = index(by_seed, ("profile", "checkpoint_step", "budget_pct", "seed"))
    pairs = index(paired, ("comparison", "left_profile", "budget_pct"))
    colors = {0: "#707780", EARLY: "#13885f", MIDDLE: "#ca621c", FINAL: "#2254a4"}
    seed_colors = ("#1e64b4", "#924a89", "#07846e")

    def panel(axes, ylabel, ylim=None):
        for p, ax in zip(PROFILE, axes.flat):
            ax.set(title=NAMES[p], xlim=(-2, 102), xticks=BUDGETS, xlabel="Ngân sách sửa danh nghĩa (%)", ylabel=ylabel)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(axis="y", color="#e1e6ed", linewidth=.7)
            ax.axvline(20, linestyle="--", linewidth=1, color="#798ba2", alpha=.7)
            yield p, ax

    def finish(fig, title, name):
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.savefig(plots / name, dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    for p, ax in panel(axes, "Đạt goal upstream (%)", (-3, 103)):
        random_profile = "wide_fullyconv2" if p == "wide_cnn2" else p
        for step in (0, EARLY, MIDDLE, FINAL):
            profile = random_profile if step == 0 else p
            if (profile, step, 0) not in table:
                continue
            values = [table[profile, step, b]["success_pct"] for b in BUDGETS]
            ax.plot(BUDGETS, values, ":" if step == 0 else "-o", color=colors[step], ms=3.5, lw=2, label=STEPS[step])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    finish(fig, "Tỷ lệ đạt mục tiêu theo ngân sách và checkpoint", "success_by_budget.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    for p, ax in panel(axes, "Đạt goal upstream (%)", (-3, 103)):
        for s, color in zip(SEEDS, seed_colors):
            ax.plot(BUDGETS, [seeds[p, FINAL, b, s]["success_pct"] for b in BUDGETS], "-o",
                    ms=3, lw=1.5, color=color, label=f"Seed {s}")
        ax.plot(BUDGETS, [table[p, FINAL, b]["success_pct"] for b in BUDGETS], "--",
                lw=2, color="#182437", label="Trung bình")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    finish(fig, "40,96 triệu transition · Kết quả từng seed", "seed_curves_40m.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained", sharey=True)
    for p, ax in panel(axes, "40,96 − 20,48 triệu (điểm %)"):
        ax.axhline(0, lw=1, color="#8894a2")
        values = [pairs["20m_to_40m", p, b]["delta_pp"] for b in BUDGETS]
        ax.bar(BUDGETS, values, width=6.7, color=["#18796e" if y >= 0 else "#b24c3e" for y in values])
    finish(fig, "Chênh lệch tỷ lệ đạt goal trên các cặp seed–map", "paired_deltas.png")

    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    ax.set(xlabel="Ngân sách sửa danh nghĩa (%)", ylabel="Đạt goal upstream (%)", xticks=BUDGETS, ylim=(-3, 103))
    ax.grid(axis="y", color="#e1e6ed", linewidth=.7)
    ax.axvline(20, linestyle="--", linewidth=1, color="#798ba2", alpha=.7)
    for p, color in (("wide_fullyconv2", "#2254a4"), ("wide_cnn2", "#ca621c")):
        ax.plot(BUDGETS, [table[p, FINAL, b]["success_pct"] for b in BUDGETS], "-o", ms=4, lw=2, color=color, label=NAMES[p])
    ax.legend(frameon=False)
    finish(fig, "Hai cấu hình Wide tại 40,96 triệu transition", "wide_40m_comparison.png")


def main():
    rows = episodes()
    by_seed, summary = all_summaries(rows)
    pairs, paired_seed, paired = comparisons(rows)
    for name, content in (("per_seed", by_seed), ("summary", summary), ("paired_episodes", pairs),
                          ("paired_per_seed", paired_seed), ("paired_summary", paired)):
        write_csv(HERE / f"{name}.csv", content)
    plot(summary, by_seed, paired)
    print(f"SUMMARY {len(summary)}, seed rows {len(by_seed)}, paired detail {len(pairs)}", flush=True)


if __name__ == "__main__":
    main()

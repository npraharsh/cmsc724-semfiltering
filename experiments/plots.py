"""Draw the figures in experiments/results/figures/ from the result CSVs.

    python experiments/plots.py

Each figure is skipped (with a message) if the CSV it needs does not exist
yet. Every figure title says whether its numbers are REPLAYED (logged
answers fed through the cascade) or LIVE (real SQL runs).

The CSVs next to the figures are the table view of the same numbers.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
FIGURES = RESULTS / "figures"

# Validated categorical palette (first three slots, light mode).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#8a8984"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

METHOD_COLORS = {"logprob": BLUE, "verbalized": ORANGE, "n/a": GRAY}
PLAN_LABELS = {
    "large": "large only",
    "small": "small only",
    "small_large": "small → large",
    "tier1_large": "tier1 → large",
    "tier1_small": "tier1 → small",
    "full": "full cascade",
}

# Label positions (in points, relative to the dot) for dots that would overlap.
LABEL_OFFSETS = {
    ("full", "verbalized"): (-10, -14),
    ("full", "logprob"): (-60, -14),
    ("large", "n/a"): (-10, 8),
    ("small_large", "verbalized"): (-60, 8),
}


def read(name):
    path = RESULTS / name
    if not path.exists():
        print("skip: missing", path.relative_to(ROOT))
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value in (None, ""):
        return None
    return float(value)


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    path = FIGURES / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


def plot_cost_vs_f1():
    rows = read("ablation_replayed.csv")
    if not rows:
        return
    rows = [r for r in rows if r["dataset"] == "ALL"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, color in METHOD_COLORS.items():
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        xs = [number(r["cost_vs_large_only"]) for r in group]
        ys = [number(r["f1"]) for r in group]
        label = "both methods (no Tier 2)" if method == "n/a" else method + " confidence"
        ax.scatter(xs, ys, s=64, color=color, edgecolor=SURFACE, linewidth=2, label=label, zorder=3)
        for r, x, y in zip(group, xs, ys):
            # Points near the top-right crowd together; move a few labels.
            offset = LABEL_OFFSETS.get((r["plan"], method), (6, 4))
            ax.annotate(PLAN_LABELS.get(r["plan"], r["plan"]), (x, y), textcoords="offset points",
                        xytext=offset, fontsize=8, color=TEXT_SECONDARY)
    style(ax, "F1 vs. estimated cost, all datasets (REPLAYED)",
          "estimated cost relative to large-only (1.0 = same)", "F1")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "cost_vs_f1.png")


def plot_reliability():
    rows = read("calibration_reliability.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color=GRAY, linewidth=1, label="perfect calibration")
    for method in ("logprob", "verbalized"):
        bins = {}
        for r in rows:
            if r["method"] != method or r["split"] != "test" or int(r["count"]) == 0:
                continue
            key = r["bin_low"]
            total = bins.setdefault(key, [0, 0.0, 0.0])
            count = int(r["count"])
            total[0] += count
            total[1] += number(r["mean_confidence"]) * count
            total[2] += number(r["accuracy"]) * count
        points = sorted((v[1] / v[0], v[2] / v[0]) for v in bins.values())
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", markersize=8,
                linewidth=2, color=METHOD_COLORS[method], label=method)
    style(ax, "Small-model calibration, test split (REPLAYED)", "stated confidence", "actual accuracy")
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "reliability.png")


def plot_threshold_sweep():
    rows = read("threshold_sweep_replayed.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in ("logprob", "verbalized"):
        group = [r for r in rows if r["method"] == method]
        points = sorted((number(r["escalated_fraction"]), number(r["accuracy"])) for r in group)
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", markersize=5,
                linewidth=2, color=METHOD_COLORS[method], label=method)
    style(ax, "small → large: accuracy vs. share sent to large model (REPLAYED)",
          "fraction of rows escalated to the large model", "accuracy")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "threshold_sweep.png")


def plot_tier_mix():
    rows = read("ablation_replayed.csv")
    if not rows:
        return
    rows = [r for r in rows if r["dataset"] == "ALL" and r["method"] in ("logprob", "n/a")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = [PLAN_LABELS.get(r["plan"], r["plan"]) for r in rows]
    left = [0.0] * len(rows)
    for tier, color in ((1, BLUE), (2, ORANGE), (3, AQUA)):
        values = [number(r["decided_tier" + str(tier)]) / number(r["n"]) for r in rows]
        ax.barh(names, values, left=left, color=color, edgecolor=SURFACE, linewidth=2,
                label="decided by Tier " + str(tier), height=0.6)
        for i, value in enumerate(values):
            if value >= 0.08:
                ax.text(left[i] + value / 2, i, "{:.0%}".format(value), ha="center", va="center",
                        fontsize=8, color="white")
        left = [a + b for a, b in zip(left, values)]
    style(ax, "Which tier made the final decision (logprob, REPLAYED)", "share of test rows", "")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "tier_mix.png")


def plot_tier1_scores():
    rows = read("calibration_tier1.csv")
    if not rows:
        return
    datasets = []
    for r in rows:
        if r["dataset"] not in datasets:
            datasets.append(r["dataset"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    width = 0.38
    for offset, (score, color) in enumerate((("raw", BLUE), ("contrastive", ORANGE))):
        values = []
        precisions = []
        for name in datasets:
            match = [r for r in rows if r["dataset"] == name and r["score_type"] == score][0]
            values.append(number(match["test_coverage"]))
            precisions.append(number(match["test_precision"]))
        positions = [i + (offset - 0.5) * width for i in range(len(datasets))]
        ax.bar(positions, values, width=width - 0.04, color=color, label=score + " score")
        for x, value, precision in zip(positions, values, precisions):
            label = "{:.0%}".format(value)
            if precision is not None:
                label = label + "\nprec {:.2f}".format(precision)
            ax.text(x, value + 0.01, label, ha="center", va="bottom", fontsize=7, color=TEXT_SECONDARY)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    style(ax, "Tier 1: test rows decided without an LLM, and their test precision\n"
              "(thresholds fit on dev for precision 0.95)", "", "share of test rows")
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "tier1_coverage.png")


def plot_batching():
    rows = read("live_runs.csv")
    if not rows:
        return
    rows = [r for r in rows if r["experiment"] == "batching" and r["config"].startswith("small_batch")]
    if not rows:
        print("skip: no batching rows in live_runs.csv")
        return
    # If both a quick and a full live run exist, plot the larger slice.
    largest = max(int(r["rows"]) for r in rows)
    rows = [r for r in rows if int(r["rows"]) == largest]
    rows.sort(key=lambda r: int(r["setting_batch_size"]))
    sizes = [r["setting_batch_size"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    seconds = [number(r["seconds_per_row"]) for r in rows]
    f1 = [number(r["f1"]) for r in rows]
    axes[0].bar(sizes, seconds, color=BLUE, width=0.6)
    for i, value in enumerate(seconds):
        axes[0].text(i, value, "{:.1f}s".format(value), ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    style(axes[0], "Small model: wall-clock seconds per row (LIVE)", "batch size", "seconds per row")
    axes[1].bar(sizes, f1, color=BLUE, width=0.6)
    for i, value in enumerate(f1):
        axes[1].text(i, value, "{:.2f}".format(value), ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    style(axes[1], "Small model: F1 (LIVE, " + str(largest) + " rows)", "batch size", "F1")
    axes[1].set_ylim(0, 1.05)
    save(fig, "batching.png")


def main():
    plot_cost_vs_f1()
    plot_reliability()
    plot_threshold_sweep()
    plot_tier_mix()
    plot_tier1_scores()
    plot_batching()
    return 0


if __name__ == "__main__":
    sys.exit(main())

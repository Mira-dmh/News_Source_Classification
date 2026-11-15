"""Line charts of per-epoch validation metrics, for the report.

    python -m pipeline.plot                                  # every non-final run
    python -m pipeline.plot --runs baseline ngram ngram_nochar --out runs/main.png

Colors follow the run's row in runs/summary.csv, so a run keeps its color in
every figure. runs/summary.csv is the table view (test accuracy, timing, etc.).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# Validated categorical order (light surface); never cycled. Markers are the
# secondary encoding so lines stay distinguishable in grayscale print.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def select_runs(runs_dir: Path, names: Optional[Sequence[str]]) -> List[Dict[str, str]]:
    summary = read_csv(runs_dir / "summary.csv")
    for i, row in enumerate(summary):
        row["slot"] = str(i)
    rows = [r for r in summary if r["final"] != "True"] if not names else \
        [r for n in names for r in summary if r["run"] == n]
    missing = set(names or []) - {r["run"] for r in rows}
    if missing:
        raise SystemExit(f"Not in {runs_dir}/summary.csv: {sorted(missing)}")
    if len(rows) > len(SERIES):
        print(f"{len(rows)} runs; plotting the first {len(SERIES)}. Use --runs to pick.")
        rows = rows[:len(SERIES)]
    return rows


def style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=8)
    ax.set_xlabel("Epoch", color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def main() -> None:
    p = argparse.ArgumentParser(description="Plot validation curves of training runs.")
    p.add_argument("--runs", nargs="*", help="run names (default: all non-final runs)")
    p.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    p.add_argument("--out", default=None, help="output .png/.pdf (default runs/val_curves.png)")
    args = p.parse_args()
    runs_dir = Path(args.runs_dir)
    out = Path(args.out) if args.out else runs_dir / "val_curves.png"

    rows = select_runs(runs_dir, args.runs)
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    for row in rows:
        metrics = read_csv(runs_dir / row["run"] / "metrics.csv")
        if not metrics or "val_acc" not in metrics[0]:
            continue
        slot = int(row["slot"]) % len(SERIES)
        color, marker = SERIES[slot], MARKERS[slot]
        epochs = [int(m["epoch"]) for m in metrics]
        acc = [float(m["val_acc"]) for m in metrics]
        loss = [float(m["val_loss"]) for m in metrics]
        label = f"{row['run']}  (val {float(row['val_acc']):.1%}, test {float(row['test_acc']):.1%})"
        if len(epochs) == 1:  # closed-form fit (e.g. linear): a dashed reference line, no curve
            ax_acc.axhline(acc[0], color=color, linewidth=2, linestyle="--", label=label + ", no epochs")
            ax_loss.axhline(loss[0], color=color, linewidth=2, linestyle="--")
            continue
        common = dict(color=color, linewidth=2, marker=marker, markersize=4.5,
                      markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax_acc.plot(epochs, acc, label=label, **common)
        ax_loss.plot(epochs, loss, **common)
        best = int(row["best_epoch"])
        ax_acc.plot([best], [acc[best - 1]], marker=marker, markersize=9, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=5)

    style_axis(ax_acc, "Validation accuracy (large marker = selected epoch)")
    ax_acc.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))  # whole-percent ticks
    ax_acc.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    style_axis(ax_loss, "Validation loss (cross-entropy)")
    fig.legend(loc="upper center", ncol=min(3, len(rows)), frameon=False, fontsize=8.5,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86 if len(rows) > 3 else 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"Saved {out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()

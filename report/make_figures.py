"""Figures for the report, drawn from the saved result tables (no data or training needed).

    python report/make_figures.py      (or: make report)

Writes report/figures/{eda,rollout,per_class,calibration}.pdf.
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "report" / "figures"
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#1f1f1f", "#6b6b6b"
EXAMPLE_PREFIX = 1036       # one of the four examples written by the generation study

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def eda():
    """Two findings behind the history features: memory fades with distance, and events burst then go quiet."""
    memory = pd.read_csv(RESULTS / "eda_dynamics" / "memory_by_lag.csv")
    hazard = pd.read_csv(RESULTS / "eda_dynamics" / "hazard_ratio_since_last.csv", index_col=0).loc[:45]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.2))
    left.plot(memory.lag, memory.extra_info_given_current_nats, color=BLUE, lw=2, marker="o", ms=3.5,
              markeredgecolor="white", markeredgewidth=0.5)
    left.set_xlabel("events back")
    left.set_ylabel("extra information (nats)")
    left.set_title("(a) Memory fades with distance", loc="left")
    for name, color in (("COOLING_FAULT", ORANGE), ("MAINTENANCE_CHECK", AQUA)):
        right.plot(hazard.index, hazard[name], color=color, lw=1.6, label=name)
    right.axhline(1, color=GREY, lw=0.8, ls="--")
    right.set_yscale("log")
    right.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    right.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    right.set_xlabel("events since this type last occurred")
    right.set_ylabel("chance next (x usual)")
    right.set_title("(b) Bursts, quiet spells, a rhythm", loc="left")
    right.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "eda.pdf")


def rollout():
    """One held-out prefix: its last events, the real continuation and two sampled ones, one row per event type."""
    examples = pd.read_csv(RESULTS / "generation" / "examples.csv")
    rows = examples[examples.prefix == EXAMPLE_PREFIX].set_index("kind")["events"].str.split()
    tail = rows.filter(like="prefix").iloc[0]
    series = [("real continuation", rows["real continuation"], BLUE, "o"),
              ("GRU sample 1", rows["GRU sample 1"], ORANGE, "s"),
              ("GRU sample 2", rows["GRU sample 2"], AQUA, "^")]
    order = sorted({e for _, s, _, _ in series for e in s} | set(tail))
    y = {e: i for i, e in enumerate(order)}
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 5.6), sharex=True, sharey=True)
    for ax, (label, events, color, marker) in zip(axes, series):
        steps = np.arange(1, len(events) + 1)
        ax.plot(np.arange(-len(tail) + 1, 1), [y[e] for e in tail], color=GREY, lw=0.6, alpha=0.6, marker="o", ms=4)
        ax.plot(steps, [y[e] for e in events], color=color, lw=0.6, alpha=0.35)
        ax.plot(steps, [y[e] for e in events], ls="none", color=color, marker=marker, ms=5,
                markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
        ax.text(1.01, 0.5, label, transform=ax.transAxes, color=INK, va="center", fontsize=8)
        ax.set_yticks(range(len(order)), order)
    axes[0].text(-len(tail) + 1, len(order) - 0.2, "prefix (observed)", color=MUTED, fontsize=7, va="bottom")
    axes[-1].set_xlabel("step (0 = last observed event; 1-30 = continuation)")
    fig.suptitle("One held-out prefix: the real ending and two GRU continuations", x=0.02, ha="left", fontsize=9)
    fig.savefig(OUT / "rollout.pdf")


def per_class():
    """Mean loss per true next event for the GRU and the trees, ordered by the event's share of the GRU's loss."""
    table = pd.read_csv(RESULTS / "error_analysis" / "per_class.csv").iloc[::-1]
    gru, trees = table.mean_loss, table.mean_loss - table.diff_vs_other
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.hlines(y, np.minimum(gru, trees), np.maximum(gru, trees), color="#d0d0d0", lw=2)
    ax.plot(trees, y, "s", color=ORANGE, ms=5, label="tuned trees", markeredgecolor="white", markeredgewidth=0.6)
    ax.plot(gru, y, "o", color=BLUE, ms=5, label="GRU", markeredgecolor="white", markeredgewidth=0.6)
    labels = [f"{t}  ({s:.0%} of rows)" for t, s in zip(table.true, table.share)]
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean Log Loss when this event comes next (lower is better)")
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Loss by true next event, ordered by share of the GRU's total loss", loc="left")
    fig.savefig(OUT / "per_class.pdf")


def calibration():
    """Accuracy against mean confidence in bins of the GRU's top probability."""
    table = pd.read_csv(RESULTS / "error_analysis" / "calibration.csv")
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax.plot(table.mean_confidence, table.accuracy, color=BLUE, lw=2, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=0.6)
    ax.text(0.98, 0.04, "dashed: perfect calibration", color=MUTED, fontsize=7, ha="right")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("mean confidence (top probability)")
    ax.set_ylabel("accuracy")
    ax.set_title("GRU calibration (ECE 0.008)", loc="left")
    fig.savefig(OUT / "calibration.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (eda, rollout, per_class, calibration):
        draw()
        print("wrote", draw.__name__)

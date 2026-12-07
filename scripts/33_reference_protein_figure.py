"""Figure for the reference-protein law.

Reads the tables written by scripts/32_reference_protein_law.py.
Run    python scripts/33_reference_protein_figure.py [project_dir] [out_png]
Code written with AI assistance (Claude).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY = "#1f4e9c", "#d9730d", "#7a7a7a"
STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42}
ROWS = [("Simulation (assumptions true)", "Simulation, assumptions true", False),
        ("Development proteins", "Development proteins", True),
        ("Locked-away proteins", "Locked-away proteins", True),
        ("Study groups", "Lab groups as units", False),
        ("Study groups, largest removed", "Lab groups, largest removed", False),
        ("Study groups, one vote each", "Lab groups, one vote each", False),
        ("Development proteins, corrected jackknife", "Corrected jackknife", False)]


def draw(tables):
    tables = Path(tables)
    dev = pd.read_csv(tables / "dev.csv")
    lock = pd.read_csv(tables / "lockbox.csv")
    score = pd.read_csv(tables / "scorecard.csv").set_index("test")

    # Methods:
    # 1. Panels a and b: mean over 200 random choices of reference proteins of the blend's accuracy on held-out proteins.
    # 2. Accuracy is the correlation of the blend with normal-scored measurements, averaged over held-out experiments.
    # 3. The forecast uses only a pilot of 30 reference proteins; the grey line is the best single model on the same experiments.
    # 4. Panel c: predicted divided by measured gain in accuracy from more reference proteins, one dot per test.
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.12, 0.85], wspace=0.14)
    axes = [fig.add_subplot(gs[0, 0])]
    axes.append(fig.add_subplot(gs[0, 1], sharey=axes[0]))
    for ax, d, title in ((axes[0], dev, r"$\bf{a}$  Development: close"),
                         (axes[1], lock, r"$\bf{b}$  Locked away: sits low")):
        t = d.groupby("n")[["act", "pred", "VenusREM"]].mean()
        ax.plot(t.index, t.act, "-o", color=BLUE, ms=3.5, lw=1.4, label="measured blend")
        ax.plot(t.index, t.pred, "--s", color=ORANGE, ms=3.5, mfc="white", lw=1.2,
                label="forecast from 30-protein pilot")
        ax.plot(t.index, t.VenusREM, ":", color=GREY, lw=1.3, label="best single model")
        ax.set_title(title)
        ax.set_xlabel("Reference proteins")
        ax.set_xlim(0, t.index.max() * 1.08)
    axes[0].set_ylim(0.50, 0.605)
    axes[0].set_ylabel("Accuracy on new proteins (r)")
    plt.setp(axes[1].get_yticklabels(), visible=False)

    cx = fig.add_subplot(gs[0, 3])
    cx.axvspan(0.75, 1.25, color="#e8eef7", zorder=0)
    cx.axvline(1.0, color=GREY, lw=0.8, zorder=1)
    for k, (key, _, preset) in enumerate(ROWS):
        v = score.gain_ratio[key]
        cx.plot(v, k, "o", ms=5, color=BLUE, mfc=BLUE if preset else "white", zorder=3)
        if v > 2:
            cx.text(v, k - 0.45, f"{v:.1f}x", ha="center", va="bottom", fontsize=7, color=BLUE)
    cx.set_yticks(range(len(ROWS)))
    cx.set_yticklabels([r[1] for r in ROWS])
    cx.set_ylim(len(ROWS) - 0.4, -0.8)
    cx.set_xlim(0.6, 3.8)
    cx.set_xticks([1, 2, 3])
    cx.set_xlabel("Predicted / measured gain")
    cx.set_title(r"$\bf{c}$  Gain runs high")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.36, -0.04), ncol=3)
    return fig


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "plots" / "theory_blend" / "reference_protein_law.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        draw(root / "results" / "theory_blend" / "rerun").savefig(out)
    print("saved", out)

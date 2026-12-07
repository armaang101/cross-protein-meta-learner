"""Redraw of the floppy-site figure (same numbers as script 38, from its result CSVs) with two layout fixes:
legend no longer covers a bar value, "pass bar" text no longer sits on its line.
Usage: python 39_compbio_figure_redraw.py <resultsdir> <figure.png>      Needs: numpy, pandas, matplotlib."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(OUT):
    mt = pd.read_csv(f"{OUT}/floppy_vs_folded_matched.csv")
    raw = pd.read_csv(f"{OUT}/floppy_vs_folded.csv").set_index("scorer")
    con = pd.read_csv(f"{OUT}/contrasts.csv").set_index("contrast"); fs_ = pd.read_csv(f"{OUT}/fewshot_contrasts.csv")
    fs_ = fs_[(fs_.k == 48) & (fs_.assays_set == "all")].set_index("contrast")
    names = ["VenusREM", "plain average of 95", "A3 (headline blend)"]; short = ["Venus\nREM", "mean\nof 95", "main\nblend"]
    raw_v = np.array([[raw.loc["A3" if n.startswith("A3") else n, c] for c in ("folded", "floppy")] for n in names])
    mat_v = mt.set_index("scorer").loc[names, ["folded_matched", "floppy_matched"]].to_numpy()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7, "axes.titlelocation": "left"})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.75))
    C1, C2 = "#33548c", "#e08a2e"
    for k, (v, title) in enumerate([(raw_v, "a  All variants"), (mat_v, "b  Matched lab scores")]):
        x = np.arange(3)
        for j, (col, lab) in enumerate([(C1, "folded sites"), (C2, "floppy sites")]):
            bars = ax[k].bar(x + (j - 0.5) * 0.38, v[:, j], 0.36, color=col, label=lab)
            for xx, h in zip(x + (j - 0.5) * 0.38, v[:, j]): ax[k].text(xx, h + 0.008, f"{h:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=6.5)
        ax[k].set_xticks(x, short); ax[k].set_ylim(0, 0.80); ax[k].set_yticks([0, .2, .4, .6]); ax[k].set_title(title, fontweight="bold")
    ax[0].set_ylabel("rank accuracy (Spearman)"); ax[0].legend(loc="upper left", ncol=1)
    items = [("headline blend\n+ floppy labels", con.loc["A3+BIO - A3 | all assays"], C2), ("headline blend\n+ fake labels", con.loc["A3+SHUF - A3 | all assays"], "#9a9a9a"),
             ("48-label tool\n+ floppy labels", fs_.loc["B2+BIO - B2"], C2), ("48-label tool\n+ fake labels", fs_.loc["B2+SHUF - B2"], "#9a9a9a")]
    for i, (lab, r, col) in enumerate(items):
        yy = 3 - i; ax[2].plot([r.lo, r.hi], [yy, yy], color=col, lw=2); ax[2].plot(r.mean_diff, yy, "o", color=col, ms=5)
    ax[2].axvline(0, color="black", lw=0.7); ax[2].axvline(0.005, color="black", lw=0.7, ls="--")
    ax[2].text(0.0047, 3.45, "pass bar", fontsize=6.5, va="bottom", ha="right")
    ax[2].set_yticks([3, 2, 1, 0], [i[0] for i in items]); ax[2].set_ylim(-0.5, 3.75); ax[2].set_xlim(-0.0025, 0.0068)
    ax[2].set_xticks([-0.002, 0, 0.002, 0.004, 0.006], ["-.002", "0", ".002", ".004", ".006"])
    ax[2].set_xlabel("gain in Spearman (95% interval)"); ax[2].set_title("c  Adding the labels", fontweight="bold")
    return fig


if __name__ == "__main__":
    fig = draw(sys.argv[1]); os.makedirs(os.path.dirname(sys.argv[2]) or ".", exist_ok=True)
    fig.savefig(sys.argv[2], dpi=300, bbox_inches="tight"); print("figure saved", sys.argv[2])

"""Crossfam figures from results/crossfam CSVs (written by 21_crossfam.py).
Usage: py -3.13 -I 22_crossfam_figures.py <proteingym_dir>   -> plots/crossfam/*.png
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]; R = os.path.join(root, "results", "crossfam"); PL = os.path.join(root, "plots", "crossfam")
os.makedirs(PL, exist_ok=True)
FAMS = ["ESM-2", "ProGen2", "ProGen3", "RITA", "CARP", "Tranception-noR"]
COL = dict(zip(FAMS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))  # validated, fixed order
MK = dict(zip(FAMS, ["o", "s", "D", "^", "v", "P"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})

cv = pd.read_csv(os.path.join(R, "family_curves_obs_pred.csv"))
pk = pd.read_csv(os.path.join(R, "task5_peaks.csv")).set_index("family")
pr = pd.read_csv(os.path.join(R, "task3_shared_fit_params.csv")).set_index("param")
lq, beta, ls = pr.loc["lq", "estimate"], pr.loc["beta", "estimate"], pr.loc["ls", "estimate"]


def S(rp): return (6 / np.pi) * np.arcsin(rp / 2)
def core(lnk):
    k = np.exp(lnk); a = k / (1 + k)
    return a / np.sqrt(a * a + np.exp(np.log(10) * lq + 2 * beta * lnk) + 10 ** ls)


# ---------------------------------------------------------------- 1. family curves
fig, ax = plt.subplots(figsize=(8, 5.2))
for f in FAMS:
    d = cv[cv.family == f].sort_values(["c", "checkpoint"])
    ax.fill_between(d.c, d.ci_lo, d.ci_hi, color=COL[f], alpha=0.13, lw=0)
    ax.plot(d.c, d["mean"], color=COL[f], lw=2, marker=MK[f], ms=6, markeredgecolor="#fcfcfb", markeredgewidth=1, label=f)
    b = d.loc[d["mean"].idxmax()]
    ax.plot(b.c, b["mean"], marker="o", ms=15, mfc="none", mec=INK, mew=1.4, zorder=5)
ax.plot([], [], marker="o", ms=11, mfc="none", mec=INK, ls="none", label="best checkpoint of family")
ax.set_xscale("log"); ax.set_xlabel("non-embedding parameters (log scale)")
ax.set_ylabel("mean Spearman over 217 assays (95% bootstrap CI)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_xlim(3e5, 1.2e11)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("Zero-shot fitness vs model size, six PLM families", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(PL, "family_curves.png"), dpi=160); plt.close(fig)

# ---------------------------------------------------------------- 2. collapse
fig, ax = plt.subplots(figsize=(8, 5.2))
xs = np.linspace(cv.log10_k.min() - 0.3, cv.log10_k.max() + 0.05, 300)  # data range only (q sits at its lower bound)
ax.plot(xs, S(core(np.log(10) * xs)), color=INK2, lw=2, zorder=1, label="shared fitted curve (A_f = 1), data range")
for f in FAMS:
    d = cv[cv.family == f].sort_values(["c", "checkpoint"]); A = pk.loc[f, "A"]
    ax.plot(d.log10_k, d["mean"] / A, color=COL[f], lw=1.2, marker=MK[f], ms=7, markeredgecolor="#fcfcfb",
            markeredgewidth=1, label=f"{f} (A_f={A:.2f})", zorder=3)
ax.set_xlabel("log10(c / c0_f)"); ax.set_ylabel("mean Spearman / A_f")
ax.grid(axis="y", color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("Collapse test: all families on the rescaled axis", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(PL, "collapse.png"), dpi=160); plt.close(fig)

# ---------------------------------------------------------------- 3. LOFO predicted vs actual
lo = pd.read_csv(os.path.join(R, "task4_lofo_predictions.csv")); lo = lo[lo.role == "held out"]
fig, ax = plt.subplots(figsize=(6.2, 6.2))
allv = np.r_[lo.actual_v, lo.law_v, lo.ll_v]; a0, a1 = allv.min() - 0.02, allv.max() + 0.02
ax.plot([a0, a1], [a0, a1], color=INK2, lw=1, ls="--", label="y = x")
for f in FAMS:
    d = lo[lo.family == f]
    ax.scatter(d.actual_v, d.law_v, s=55, marker=MK[f], color=COL[f], edgecolor="#fcfcfb", lw=1, zorder=3)
    ax.scatter(d.actual_v, d.ll_v, s=55, marker=MK[f], facecolor="none", edgecolor=COL[f], lw=1.6, zorder=3)
    for r in d.itertuples():
        ax.plot([r.actual_v, r.actual_v], [r.law_v, r.ll_v], color=COL[f], lw=0.6, alpha=0.6, zorder=2)
for f in FAMS: ax.scatter([], [], marker=MK[f], color=COL[f], label=f)
ax.scatter([], [], marker="o", color=INK2, label="filled: shared law")
ax.scatter([], [], marker="o", facecolor="none", edgecolor=INK2, label="open: log-linear")
ax.set_xlim(a0, a1); ax.set_ylim(a0, a1); ax.set_aspect("equal")
ax.set_xlabel("actual mean Spearman (held-out checkpoint)"); ax.set_ylabel("predicted mean Spearman")
ax.grid(color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Leave-one-family-out: fit on 2 smallest checkpoints", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(PL, "loo_prediction.png"), dpi=160); plt.close(fig)
print("figures written")

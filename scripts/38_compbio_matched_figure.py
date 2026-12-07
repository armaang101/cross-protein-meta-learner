"""Comp-bio add-on, step 5: (a) POST HOC control - floppy vs folded accuracy after matching the lab-score distribution inside
each assay; (b) one summary figure. Run after scripts 36 (fit, report) and 37.
Usage: python 38_compbio_matched_figure.py <cache_dir> <profiles.npz> <resultsdir> <figure.png>
Needs: numpy, pandas, scipy, matplotlib."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE, PROF, OUT, FIG = sys.argv[1:5]
m = pd.read_csv(f"{CACHE}/meta.csv"); z = np.load(f"{CACHE}/capped.npz"); BIO = np.load(PROF, allow_pickle=True)["BIO"]
Z = z["Z"]; y = z["y"]; a = z["assay"].astype(int); idx = [np.where(a == k)[0] for k in range(len(m))]
MOD = [str(s) for s in z["models"]]; fl = BIO[:, 0] >= 0.5


def sp(p, t): return 0.0 if np.ptp(p) == 0 else float(np.corrcoef(rankdata(p), rankdata(t))[0, 1])


P = np.empty(len(y)); af = m.fold.to_numpy()[a]
for f in range(5): P[af == f] = np.load(f"{OUT}/pred_A3_f{f}.npy")
scor = {"VenusREM": Z[:, MOD.index("VenusREM")], "plain average of 95": Z.mean(1), "A3 (headline blend)": P}
both = [k for k in range(len(m)) if fl[idx[k]].sum() >= 30 and (~fl[idx[k]]).sum() >= 30]
per = {s: [] for s in scor}; used = []; sizes = []
for k in both:
    i = idx[k]; yy = y[i]; edges = np.unique(np.quantile(yy, np.linspace(0, 1, 11)[1:-1])); bins = np.searchsorted(edges, yy, side="right"); f1 = fl[i]
    take = [(np.where((bins == b) & ~f1)[0], np.where((bins == b) & f1)[0]) for b in np.unique(bins)]
    n = sum(min(len(p), len(q)) for p, q in take)
    if n < 30: continue
    used.append(k); sizes.append(n); acc = {s: np.zeros(2) for s in scor}
    for r in range(50):
        rng = np.random.default_rng([38, k, r])
        A = np.concatenate([rng.choice(p, min(len(p), len(q)), replace=False) for p, q in take if min(len(p), len(q)) > 0])
        B_ = np.concatenate([rng.choice(q, min(len(p), len(q)), replace=False) for p, q in take if min(len(p), len(q)) > 0])
        for s, v in scor.items(): acc[s] += (sp(v[i][A], yy[A]), sp(v[i][B_], yy[B_]))
    for s in scor: per[s].append(acc[s] / 50)


def boot(assays, d):
    uu, inv = np.unique(m.UniProt_ID.to_numpy()[assays], return_inverse=True)
    dr = np.random.default_rng(0).integers(0, len(uu), (2000, len(uu))); cnt = np.zeros((2000, len(uu)))
    np.add.at(cnt, (np.repeat(np.arange(2000), len(uu)), dr.ravel()), 1); W = cnt[:, inv]
    return np.percentile(W @ d / W.sum(1), [2.5, 97.5])


rows = []
for s in scor:
    v = np.array(per[s]); d = v[:, 0] - v[:, 1]; lo, hi = boot(used, d)
    rows.append(dict(scorer=s, assays=len(used), folded_matched=v[:, 0].mean(), floppy_matched=v[:, 1].mean(), drop=d.mean(), lo=lo, hi=hi, better_on_folded=int((d > 0).sum())))
mt = pd.DataFrame(rows); mt.to_csv(f"{OUT}/floppy_vs_folded_matched.csv", index=False)
print("median matched variants per group", int(np.median(sizes))); print(mt.round(4).to_string(index=False))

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
    ax[k].set_xticks(x, short); ax[k].set_ylim(0, 0.70); ax[k].set_title(title, fontweight="bold")
ax[0].set_ylabel("rank accuracy (Spearman)"); ax[0].legend(loc="upper left", ncol=1)
items = [("headline blend\n+ floppy labels", con.loc["A3+BIO - A3 | all assays"], C2), ("headline blend\n+ fake labels", con.loc["A3+SHUF - A3 | all assays"], "#9a9a9a"),
         ("48-label tool\n+ floppy labels", fs_.loc["B2+BIO - B2"], C2), ("48-label tool\n+ fake labels", fs_.loc["B2+SHUF - B2"], "#9a9a9a")]
for i, (lab, r, col) in enumerate(items):
    yy = 3 - i; ax[2].plot([r.lo, r.hi], [yy, yy], color=col, lw=2); ax[2].plot(r.mean_diff, yy, "o", color=col, ms=5)
ax[2].axvline(0, color="black", lw=0.7); ax[2].axvline(0.005, color="black", lw=0.7, ls="--")
ax[2].text(0.0051, 3.45, "pass bar", fontsize=6.5, va="bottom", ha="center")
ax[2].set_yticks([3, 2, 1, 0], [i[0] for i in items]); ax[2].set_ylim(-0.5, 3.75); ax[2].set_xlim(-0.0025, 0.0068)
ax[2].set_xticks([-0.002, 0, 0.002, 0.004, 0.006], ["-.002", "0", ".002", ".004", ".006"])
ax[2].set_xlabel("gain in Spearman (95% interval)"); ax[2].set_title("c  Adding the labels", fontweight="bold")
import os; os.makedirs(os.path.dirname(FIG) or ".", exist_ok=True)
fig.savefig(FIG, dpi=300, bbox_inches="tight"); plt.close(fig)
print("figure saved", FIG)

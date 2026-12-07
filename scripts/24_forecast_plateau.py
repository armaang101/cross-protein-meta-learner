"""Forecast + plateau analysis (IMLO_FORECAST_PLATEAU_BRIEF). Choices are frozen at the top of FORECAST_REPORT.md.
Usage: py -3.13 -I 24_forecast_plateau.py <proteingym_dir>
Imports the law / fit / LOFO routines from scripts/21_crossfam.py read-only (importlib; its main block does not run).
Writes results/crossfam_v2/ and plots/crossfam_v2/ only.
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import binomtest
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]
sys.argv = [sys.argv[0], root]  # script 21 reads root (and default B) from argv at import
_spec = importlib.util.spec_from_file_location("crossfam21", os.path.join(root, "scripts", "21_crossfam.py"))
cf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cf)

OUT = os.path.join(root, "results", "crossfam_v2"); PL = os.path.join(root, "plots", "crossfam_v2")
os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
B = 10_000
SS = np.random.SeedSequence(0).spawn(10)
FAMLIST, FAM_SL, LC = cf.FAMLIST, cf.FAM_SL, cf.LC
CKN = np.array(cf.CK)
meta = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[cf.IDS]
sc = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv")).set_index("DMS ID").loc[cf.IDS]
prot = pd.factorize(meta.UniProt_ID)[0]
Y = cf.Y; MEAN = Y.mean(0); N = len(Y)


def boot_weights(idx, ss, nb=B):
    pr = prot[idx]; up, inv = np.unique(pr, return_inverse=True)
    draws = np.random.default_rng(ss).integers(0, len(up), (nb, len(up)))
    cnt = np.zeros((nb, len(up))); np.add.at(cnt, (np.repeat(np.arange(nb), len(up)), draws.ravel()), 1)
    return cnt[:, inv]


def pci(a): return np.percentile(a, [2.5, 97.5])
def fmt(e, lo, hi, nd=4): return f"{e:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


W217 = boot_weights(np.arange(N), SS[0])
def clustered(dvec):
    mb = W217 @ dvec / W217.sum(1); lo, hi = pci(mb); return dvec.mean(), lo, hi


# ================================================================ Task A: noise floor
pairs = [("ProGen2 M vs Base", "Progen2 M", "Progen2 Base", True, "same architecture and count; recipe differs (context 1024 vs 2048, LR, warm-up, clip, steps)"),
         ("ESM-1b vs ESM-1v (single)", "ESM-1b", "ESM-1v (single)", False, "INFO ONLY: same architecture/size, different corpus (UR50 vs UR90); not used for eps")]
ra = []
for name, c1, c2, acc, why in pairs:
    dv = sc[c2].to_numpy(float) - sc[c1].to_numpy(float); m, lo, hi = clustered(dv)
    ra.append(dict(pair=name, first=c1, second=c2, accepted=acc, reason=why, n_assays=N, mean_diff=m, sd_diff=dv.std(ddof=1),
                   ci_lo=lo, ci_hi=hi, mean_ci=fmt(m, lo, hi), abs_bound=max(abs(lo), abs(hi))))
ta = pd.DataFrame(ra)
acc = ta[ta.accepted]; EPS = float(acc.abs_bound.max()); EPS_PAIR = acc.loc[acc.abs_bound.idxmax(), "pair"]
EPS_INFO = float(ta.abs_bound.max())
ta["eps"] = EPS; ta["eps_set_by"] = EPS_PAIR; ta["eps_info_incl_rejected"] = EPS_INFO
ta.to_csv(os.path.join(OUT, "noise_floor.csv"), index=False)

# ================================================================ Task B: LOFO forecast vs fair baselines
saved = pd.read_csv(os.path.join(root, "results", "crossfam", "task4_lofo_predictions.csv"), float_precision="round_trip")
lres = cf.lofo_one(MEAN, LC, 7)  # same call and seed as script 21 main
match = all(np.array_equal(saved[saved.family == f].law_v.to_numpy(), lres[f]["law"]) and
            np.array_equal(saved[saved.family == f].ll_v.to_numpy(), lres[f]["ll"]) for f in FAMLIST)
slope2 = {f: (MEAN[FAM_SL[f][1]] - MEAN[FAM_SL[f][0]]) / (LC[FAM_SL[f][1]] - LC[FAM_SL[f][0]]) for f in FAMLIST}
rowsB, fam = [], {}
for f in FAMLIST:
    sl = FAM_SL[f]; x = LC[sl]; o = MEAN[sl]; r = lres[f]
    pr = dict(LAW=r["law"], LL2=r["ll"], FLAT=np.full(len(sl), o[1]))
    bp = np.mean([slope2[g] for g in FAMLIST if g != f]); xm, ym = x[:2].mean(), o[:2].mean()
    pr["LLP"] = ym + bp * (x - xm)
    fam[f] = {}
    for m, p in pr.items():
        fam[f][m] = dict(rmse=np.sqrt(((p[2:] - o[2:]) ** 2).mean()), err_largest=p[-1] - o[-1])
    for j in range(len(sl)):
        rowsB.append(dict(family=f, checkpoint=CKN[sl][j], log10_c=x[j], role="fit (2 smallest)" if j < 2 else "predicted",
                          actual=o[j], **{m: pr[m][j] for m in pr}, LLP_slope=bp))
pd.DataFrame(rowsB).to_csv(os.path.join(OUT, "forecast_lofo.csv"), index=False)

old = pd.read_csv(os.path.join(root, "results", "crossfam", "task4_lofo_summary.csv")).set_index("family")
rowsS = []
for f in FAMLIST:
    rowsS.append(dict(scope="per family", family=f, n_predicted=len(FAM_SL[f]) - 2,
                      **{f"rmse_{m}": fam[f][m]["rmse"] for m in ["LAW", "LL2", "FLAT", "LLP"]},
                      **{f"err_largest_{m}": fam[f][m]["err_largest"] for m in ["LAW", "LL2", "FLAT", "LLP"]}))
rngF = np.random.default_rng(SS[1]); FB = {6: rngF.integers(0, 6, (B, 6)), 5: rngF.integers(0, 5, (B, 5))}
gate = {}
for nset, fl in [(6, FAMLIST), (5, [f for f in FAMLIST if f != "ESM-2"])]:
    for bl in ["LL2", "FLAT", "LLP"]:
        dv = np.array([fam[f]["LAW"]["rmse"] - fam[f][bl]["rmse"] for f in fl]); k = int((dv < 0).sum())
        mb = dv[FB[nset]].mean(1); lo, hi = pci(mb)
        rowsS.append(dict(scope=f"family-level, n={nset}" + (" (ESM-2 excluded)" if nset == 5 else ""), family=f"LAW vs {bl}",
                          law_better_count=f"{k}/{nset}", sign_test_p_two_sided=binomtest(k, nset, 0.5).pvalue,
                          mean_rmse_diff=dv.mean(), ci_lo=lo, ci_hi=hi, mean_rmse_diff_ci=fmt(dv.mean(), lo, hi),
                          share_boot_negative=float((mb < 0).mean())))
        if nset == 6: gate[bl] = (k, dv.mean())
rowsS.append(dict(scope="assay-bootstrap pooled (OLD, cross-family Task 4, 2,000 resamples; continuity only)", family="LAW vs LL2",
                  mean_rmse_diff_ci=old.loc["DIFF law - loglinear", "rmse_law"]))
G5 = all(gate[b][0] >= 5 and gate[b][1] < 0 for b in gate)
rowsS.append(dict(scope="GATE", family="G5", G5=G5, law_better_counts=";".join(f"{b}:{gate[b][0]}/6" for b in gate),
                  lofo_rerun_matches_saved_task4=match))
tb = pd.DataFrame(rowsS); tb.to_csv(os.path.join(OUT, "forecast_family_stats.csv"), index=False)

# ================================================================ Task D: plateau test
steps = []
for f in FAMLIST:
    cols = [c for _, c in cf.FAMS[f]]; names = [c for c, _ in cf.FAMS[f]]
    if f == "ProGen2":
        pl = [("ProGen2_S", "ProGen2_M"), ("ProGen2_S", "ProGen2_Base"), ("ProGen2_M", "ProGen2_Base"),
              ("ProGen2_M", "ProGen2_L"), ("ProGen2_Base", "ProGen2_L"), ("ProGen2_L", "ProGen2_XL")]
        steps += [("adjacent", f, a, b) for a, b in pl]
    else:
        steps += [("adjacent", f, names[i], names[i + 1]) for i in range(len(names) - 1)]
steps += [("named", "ESM-2", "ESM2_650M", "ESM2_3B"), ("named", "ESM-2", "ESM2_650M", "ESM2_15B"),
          ("named", "ESM-2", "ESM2_3B", "ESM2_15B"), ("named", "ProGen2", "ProGen2_Base", "ProGen2_XL"),
          ("named", "ProGen2", "ProGen2_M", "ProGen2_XL")]
ci_of = {c: i for i, c in enumerate(cf.CK)}
rowsD = []
for kind, f, a, b in steps:
    dv = Y[:, ci_of[b]] - Y[:, ci_of[a]]; m, lo, hi = clustered(dv)
    cls = "DECLINE" if hi < 0 else "RISE" if lo > 0 else "EQUIVALENT" if (lo >= -EPS and hi <= EPS) else "INDETERMINATE"
    rowsD.append(dict(kind=kind, family=f, step=f"{a} -> {b}", n_assays=N, mean_diff=m, ci_lo=lo, ci_hi=hi,
                      mean_ci=fmt(m, lo, hi), eps=EPS, classification=cls, within_eps=bool(lo >= -EPS and hi <= EPS)))
td = pd.DataFrame(rowsD)
g6row = td[(td.kind == "named") & (td.step == "ESM2_650M -> ESM2_15B")].iloc[0]
td["G6_contrast"] = (td.kind == "named") & (td.step == "ESM2_650M -> ESM2_15B")
td.to_csv(os.path.join(OUT, "plateau_steps.csv"), index=False)

# ================================================================ Task C: next-scale-up
rowsC = []
for f in FAMLIST:
    sl = FAM_SL[f]; x = LC[sl]; o = MEAN[sl]; r = lres[f]
    tr = [g for g in FAMLIST if g != f]; lq, beta, ls, _, _ = cf.Spec(tr, True, "gm").unpack(r["th"]); Ah = r["A"]
    fitx, fity = x[:-1], o[:-1]
    pred = lambda lc0, xs: Ah * cf.S(cf.core(np.log(10) * (xs - lc0), lq, beta, ls))
    grid = np.linspace(2, 16, 281); g0 = grid[int(np.argmin([((pred(g, fitx) - fity) ** 2).sum() for g in grid]))]
    rr = least_squares(lambda v: pred(v[0], fitx) - fity, [g0], bounds=([2], [16])); p_law = float(pred(rr.x[0], x[-1:])[0])
    y2 = o[-2]; p_flat = y2
    if f == "ProGen2":  # M and Base share x: use their mean as the 764M point
        xa, ya = x[1], o[1:3].mean(); xb, yb = x[3], o[3]
    else:
        xa, ya, xb, yb = x[-3], o[-3], x[-2], o[-2]
    p_last = yb + (yb - ya) / (xb - xa) * (x[-1] - xb)
    act = np.sign(o[-1] - y2)
    for m, p in [("LAW", p_law), ("FLAT", p_flat), ("LAST-STEP", p_last)]:
        rowsC.append(dict(family=f, largest=CKN[sl][-1], n_fit_points=len(fitx), method=m, predicted=p, actual=o[-1],
                          signed_error=p - o[-1], actual_final_step=o[-1] - y2,
                          sign_correct=bool(m != "FLAT" and np.sign(p - y2) == act),
                          lc0_fit=rr.x[0] if m == "LAW" else np.nan))
tc = pd.DataFrame(rowsC); tc.to_csv(os.path.join(OUT, "forecast_nextscale.csv"), index=False)

# ================================================================ Task E (EXPLORATORY)
st = pd.read_csv(os.path.join(root, "results", "crossfam_depth", "setup.csv"), float_precision="round_trip").iloc[0]
neff = meta.MSA_Neff_L.to_numpy(float); keep = np.where(neff > 0)[0]
d = np.log10(neff[keep]); z = (d - d.mean()) / d.std(ddof=1)
dd = (Y[:, ci_of["ESM2_15B"]] - Y[:, ci_of["ESM2_650M"]])[keep]
q = np.searchsorted([st.q25, st.q50, st.q75], d, side="left")
WE = boot_weights(keep, SS[2])
rowsE = []
for qi in range(4):
    msk = q == qi; mb = (WE[:, msk] @ dd[msk]) / WE[:, msk].sum(1); lo, hi = pci(mb)
    rowsE.append(dict(item=f"Q{qi + 1} mean d (15B - 650M)", n_assays=int(msk.sum()),
                      n_proteins=len(np.unique(prot[keep][msk])), estimate=dd[msk].mean(), ci_lo=lo, ci_hi=hi,
                      est_ci=fmt(dd[msk].mean(), lo, hi)))
X = np.c_[np.ones_like(z), z]
def wslope(w):
    XtWX = np.einsum("bi,ij,ik->bjk", w, X, X); XtWy = w @ (X * dd[:, None])
    return np.einsum("bjk,bk->bj", np.linalg.pinv(XtWX), XtWy)[:, 1]
s0 = np.linalg.lstsq(X, dd, rcond=None)[0][1]; sb = wslope(WE); lo, hi = pci(sb)
rowsE.append(dict(item="OLS slope of d on z (per 1 SD log10 Neff_L)", n_assays=len(keep), n_proteins=len(np.unique(prot[keep])),
                  estimate=s0, ci_lo=lo, ci_hi=hi, est_ci=fmt(s0, lo, hi)))
te = pd.DataFrame(rowsE); te["label"] = "EXPLORATORY: contrast chosen after seeing the argmax table"
te.to_csv(os.path.join(OUT, "depth_contrast_esm2.csv"), index=False)

# ================================================================ figures
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
COLF = dict(zip(FAMLIST, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MKF = dict(zip(FAMLIST, ["o", "s", "D", "^", "v", "P"]))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False})
M4 = ["LAW", "LL2", "FLAT", "LLP"]
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for i, f in enumerate(FAMLIST):
    v = [fam[f][m]["rmse"] for m in M4]; xs = np.arange(4) + (i - 2.5) * 0.06
    ax.plot(xs, v, color=COLF[f], lw=0.8, alpha=0.5, zorder=1)
    ax.scatter(xs, v, color=COLF[f], marker=MKF[f], s=55, edgecolor=BG, lw=1, zorder=3, label=f)
ax.set_yscale("log"); ax.set_xticks(range(4), ["LAW\n(shared law)", "LL2\n(line, 2 pts)", "FLAT\n(2nd-smallest)", "LLP\n(pooled slope)"])
ax.set_ylabel("RMSE over predicted checkpoints (log scale)"); ax.grid(axis="y", color=GRID, lw=0.8, which="both")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title("Leave-one-family-out forecast: one dot per held-out family (217 assays)", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(PL, "forecast_rmse_by_family.png"), dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.4, 9.0)); ys = np.arange(len(td))[::-1]
ax.axvspan(-EPS, EPS, color="#d9d8d3", alpha=0.6, lw=0, label=f"+/- eps = {EPS:.4f} ({EPS_PAIR})")
ax.axvline(0, color=INK2, lw=1, ls="--")
for y, r in zip(ys, td.itertuples()):
    ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COLF[r.family], lw=2.2 if r.kind == "named" else 1.6)
    ax.plot(r.mean_diff, y, marker=MKF[r.family], color=COLF[r.family], ms=8 if r.kind == "named" else 6, mec=BG, mew=1)
    ax.text(1.01, y, r.classification + ("  <- G6" if r.G6_contrast else ""), transform=ax.get_yaxis_transform(),
            va="center", fontsize=7.5, color=INK, fontweight="bold" if r.G6_contrast else None)
ax.set_yticks(ys, [("[named] " if r.kind == "named" else "") + r.step.replace("_", " ") for r in td.itertuples()], fontsize=7.5)
ax.set_xlabel("mean paired difference, larger minus smaller (95% UniProt-clustered CI, 217 assays)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("Plateau test: every step and named contrast", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(PL, "plateau_forest.png"), dpi=160); plt.close(fig)
print("G5", G5, "| G6 contrast", g6row.mean_ci, g6row.classification, "| eps", EPS, "| lofo matches saved", match)

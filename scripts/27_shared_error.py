"""Shared error: residual correlation r between models (IMLO_SHARED_ERROR_BRIEF). Choices are frozen at the top of SHARED_ERROR_REPORT.md.
Usage: py -3.13 -I 27_shared_error.py <proteingym_dir> [workers=2]
Imports read_assay / rcorr / zscore / FAMILIES / pass2 from scripts/13_labelfree.py read-only.
r = partial Spearman given DMS ranks, same formula as scripts/12_gated.py task 4 and scripts/13_labelfree.py pass 2.
Writes results/shared_error/ and plots/shared_error/ only.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
import importlib.util
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool

ROOT = sys.argv[1]; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
_sp = importlib.util.spec_from_file_location("labelfree13", os.path.join(ROOT, "scripts", "13_labelfree.py"))
lf = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(lf)
lf.ZIP = os.path.join(ROOT, "raw", "zero_shot_substitutions_scores.zip")

B = 2000
rd = lambda p, **kw: pd.read_csv(p, float_precision="round_trip", **kw)
MODELS = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0, nrows=1).columns.tolist()
assert len(MODELS) == 95 and set(MODELS) == set(sum(lf.FAMILIES.values(), []))
# checkpoint (param_counts.csv) -> 95-model column
CK2COL = {**{f"ESM2_{s}": f"ESM2_{s}" for s in ["8M", "35M", "150M", "650M", "3B", "15B"]},
          "ProGen2_S": "Progen2_small", "ProGen2_M": "Progen2_medium", "ProGen2_Base": "Progen2_base", "ProGen2_L": "Progen2_large", "ProGen2_XL": "Progen2_xlarge",
          **{f"ProGen3_{s}": f"Progen3_{s.lower()}" for s in ["112m", "219m", "339m", "762m", "1B", "3B"]},
          **{f"RITA_{s}": f"RITA_{s.lower()}" for s in ["S", "M", "L", "XL"]},
          **{c: c for c in ["CARP_600K", "CARP_38M", "CARP_76M", "CARP_640M"]},
          **{f"Tranception_{s}": f"Tranception_{s}_no_retrieval" for s in ["S", "M", "L"]}}
PC = rd(os.path.join(ROOT, "results", "crossfam", "param_counts.csv"))
FAMS6 = list(dict.fromkeys(PC.family)); CKS = PC.checkpoint.tolist(); assert len(CKS) == 28 and set(CKS) == set(CK2COL)
CKFAM = PC.family.to_numpy(); IDX28 = np.array([MODELS.index(CK2COL[c]) for c in CKS])
PAIRS = list(combinations(range(28), 2)); PA = np.array([p[0] for p in PAIRS]); PB = np.array([p[1] for p in PAIRS])
SAME = CKFAM[PA] == CKFAM[PB]


def assay(name):
    d = lf.read_assay(name, MODELS); y = d.DMS_score.to_numpy(float); X = d[MODELS].to_numpy(float); del d
    assert not np.isnan(X).any()
    Z, ok = lf.zscore(X); assert ok.all(); del X
    Rk = rankdata(Z, axis=0); del Z
    ry = rankdata(y); rho = lf.rcorr(Rk, ry)
    Cm = np.corrcoef(np.column_stack([Rk, ry]).T); rv = Cm[:-1, -1]
    PM = (Cm[:-1, :-1] - np.outer(rv, rv)) / np.sqrt(np.outer(1 - rv ** 2, 1 - rv ** 2))   # same formula as script 12 task 4 / 13 pass 2
    U = Rk[:, IDX28]; del Rk
    U = (U - U.mean(0)) / U.std(0)                                                          # z-scored average ranks
    obs_s = np.empty(len(PAIRS)); obs_p = np.empty(len(PAIRS))
    for c0 in range(0, len(PAIRS), 40):                                                     # chunks bound memory on the largest assay
        S = U[:, PA[c0:c0 + 40]] + U[:, PB[c0:c0 + 40]]
        obs_p[c0:c0 + 40] = lf.rcorr(S, ry); obs_s[c0:c0 + 40] = lf.rcorr(rankdata(S, axis=0), ry)
    return {"n": len(y), "rho": rho, "PM": PM, "raw": Cm[:-1, :-1][np.ix_(IDX28, IDX28)], "obs_s": obs_s, "obs_p": obs_p}


def check13(name):
    """script 13 pass2 res_corr on the same assay, for the equality assert"""
    fam_idx = [np.array([MODELS.index(m) for m in lf.FAMILIES[f]]) for f in lf.FAMILIES]
    return lf.pass2((name, MODELS, np.ones(len(MODELS)), fam_idx))["res_corr"]


def ceil_inf(rho, r): return rho / np.sqrt(rho ** 2 + (1 - rho ** 2) * r)
def ceil_m(rho, r, m): return rho / np.sqrt(rho ** 2 + (1 - rho ** 2) * (r + (1 - r) / m))


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OUT = os.path.join(ROOT, "results", "shared_error"); PL = os.path.join(ROOT, "plots", "shared_error")
    os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
    SP = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0)[MODELS]
    ids = SP.index.to_numpy(); NA = len(ids); assert NA == 216
    prot = pd.factorize(rd(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[ids, "UniProt_ID"])[0]

    with Pool(WORKERS) as pool:
        A = pool.map(assay, list(ids), chunksize=1)
        C13 = pool.map(check13, list(ids[:3]), chunksize=1)
    RHO = np.array([a["rho"] for a in A]); PMS = np.array([a["PM"] for a in A])
    d13 = max(np.abs(PMS[i] - C13[i]).max() for i in range(3)); dsp = np.abs(RHO - SP.to_numpy()).max()
    print(f"max |r - script13 res_corr| on {list(ids[:3])}: {d13:.2e};  max |rho - per_assay_model_spearman.csv|: {dsp:.2e}", flush=True)
    assert d13 < 1e-12 and dsp < 1e-12
    assert not np.isnan(PMS).any()
    RP = PMS[:, IDX28[PA], IDX28[PB]]                      # (216, 378) per-assay r for the 28-checkpoint pairs
    R28 = RHO[:, IDX28]

    # ---------------- clustered bootstrap (resample UniProt IDs, keep all their assays)
    SS = np.random.SeedSequence(0).spawn(2)
    up, inv_ = np.unique(prot, return_inverse=True)
    dr = np.random.default_rng(SS[0]).integers(0, len(up), (B, len(up)))
    CNTc = np.zeros((B, len(up))); np.add.at(CNTc, (np.repeat(np.arange(B), len(up)), dr.ravel()), 1)
    W = CNTc[:, inv_]                                      # (B, 216) assay multiplicities
    BIDX = [np.repeat(np.arange(NA), W[b].astype(int)) for b in range(B)]
    pci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    f4 = lambda e, lo, hi, sg="": f"{e:{sg}.4f} [{lo:{sg}.4f}, {hi:{sg}.4f}]"
    def wmean(v): b = W @ v / W.sum(1); return v.mean(), *pci(b)

    # ---------------- Task 1
    pmed = np.median(RP, 0); BPM = np.array([np.median(RP[ix], 0) for ix in BIDX])          # (B, 378)
    plo, phi = np.percentile(BPM, [2.5, 97.5], axis=0)
    t1 = pd.DataFrame({"checkpoint_a": [CKS[a] for a in PA], "checkpoint_b": [CKS[b] for b in PB], "family_a": CKFAM[PA], "family_b": CKFAM[PB],
                       "pair_type": np.where(SAME, "within", "cross"), "median_r": pmed, "ci_lo": plo, "ci_hi": phi,
                       "median_r_ci": [f4(*x) for x in zip(pmed, plo, phi)], "mean_r": RP.mean(0)})
    t1.to_csv(os.path.join(OUT, "pair_residual_corr.csv"), index=False)
    pidx = {(CKS[a], CKS[b]): j for j, (a, b) in enumerate(PAIRS)}; pidx.update({(CKS[b], CKS[a]): j for j, (a, b) in enumerate(PAIRS)})

    adj = rd(os.path.join(ROOT, "results", "crossfam", "task1_adjacent_pairs.csv"))
    rows = []
    for _, r in adj.iterrows():
        a, b = [s.strip() for s in r.step.split("->")]; j = pidx[(a, b)]
        rows.append(dict(family=r.family, step=r.step, r=pmed[j], r_ci_lo=plo[j], r_ci_hi=phi[j], r_ci=f4(pmed[j], plo[j], phi[j]),
                         crossfam_mean_gain=r.mean_diff, gain_ci_lo=r.ci_lo, gain_ci_hi=r.ci_hi, gain_ci=f4(r.mean_diff, r.ci_lo, r.ci_hi, "+")))
    t_adj = pd.DataFrame(rows); t_adj.to_csv(os.path.join(OUT, "adjacent_steps.csv"), index=False)

    wv = []
    def addrow(section, label, mask_or_j, n_pairs=None):
        if isinstance(mask_or_j, (int, np.integer)):
            e, lo, hi = pmed[mask_or_j], plo[mask_or_j], phi[mask_or_j]; npair = 1
        else:
            e = np.median(pmed[mask_or_j]); bb = np.median(BPM[:, mask_or_j], 1); lo, hi = pci(bb); npair = int(mask_or_j.sum())
        wv.append(dict(section=section, quantity=label, n_pairs=npair, estimate=e, ci_lo=lo, ci_hi=hi, estimate_ci=f4(e, lo, hi, "+" if "minus" in label else "")))
        return e
    addrow("overall", "median r, within-family pairs", SAME); addrow("overall", "median r, cross-family pairs", ~SAME)
    dW = np.median(BPM[:, SAME], 1) - np.median(BPM[:, ~SAME], 1); e = np.median(pmed[SAME]) - np.median(pmed[~SAME])
    wv.append(dict(section="overall", quantity="within minus cross", n_pairs=None, estimate=e, ci_lo=pci(dW)[0], ci_hi=pci(dW)[1], estimate_ci=f4(e, *pci(dW), "+")))
    g12 = 0
    for f in FAMS6:
        inF = (CKFAM[PA] == f) & (CKFAM[PB] == f); toF = (CKFAM[PA] == f) ^ (CKFAM[PB] == f)
        ew = addrow(f"G12 {f}", f"{f}: median within-family r", inF); ec = addrow(f"G12 {f}", f"{f}: median r to the other five families", toF)
        bd = np.median(BPM[:, inF], 1) - np.median(BPM[:, toF], 1); g12 += int(ew - ec > 0)
        wv.append(dict(section=f"G12 {f}", quantity=f"{f}: within minus to-others", n_pairs=None, estimate=ew - ec, ci_lo=pci(bd)[0], ci_hi=pci(bd)[1],
                       estimate_ci=f4(ew - ec, *pci(bd), "+")))
    j650 = pidx[("ESM2_650M", "ESM2_15B")]; addrow("ESM-2 650M vs 15B", "ESM2_650M vs ESM2_15B (script 12: 0.777)", j650)
    LARGEST = [PC[PC.family == f].checkpoint.iloc[-1] for f in FAMS6]
    for a, b in combinations(LARGEST, 2): addrow("largest checkpoints", f"{a} vs {b}", pidx[(a, b)])
    wv.append(dict(section="gate", quantity=f"G12 count: families with median within-family r > median r to the other five", n_pairs=None, estimate=g12, ci_lo=None, ci_hi=None,
                   estimate_ci=f"{g12} of 6"))
    t_wv = pd.DataFrame(wv); t_wv.to_csv(os.path.join(OUT, "within_vs_cross.csv"), index=False)

    # ---------------- Task 2: identity check
    ri, rj = R28[:, PA], R28[:, PB]
    Rraw = ri * rj + RP * np.sqrt((1 - ri ** 2) * (1 - rj ** 2))
    RAW = np.array([a["raw"][PA, PB] for a in A]); dRaw = np.abs(Rraw - RAW).max()
    implied = (ri + rj) / np.sqrt(2 * (1 + Rraw))
    OS = np.array([a["obs_s"] for a in A]); OP = np.array([a["obs_p"] for a in A])
    eS, eP = np.abs(OS - implied), np.abs(OP - implied)
    rows = []
    for lab, mk in [("within-family pairs", SAME), ("cross-family pairs", ~SAME), ("all pairs", np.ones(len(PAIRS), bool))]:
        rows.append(dict(pairs=lab, n_pairs=int(mk.sum()), n_assay_pairs=int(mk.sum()) * NA,
                         spearman_mean_abs_diff=eS[:, mk].mean(), spearman_max_abs_diff=eS[:, mk].max(), spearman_mean_signed_diff=(OS - implied)[:, mk].mean(),
                         pearson_mean_abs_diff=eP[:, mk].mean(), pearson_max_abs_diff=eP[:, mk].max(), raw_corr_reconstruction_max_abs_diff=dRaw))
    t2 = pd.DataFrame(rows); t2.to_csv(os.path.join(OUT, "ensemble_identity_check.csv"), index=False)
    worst = np.unravel_index(eS.argmax(), eS.shape)
    print(f"worst Spearman gap: {ids[worst[0]]} n={A[worst[0]]['n']} pair {CKS[PA[worst[1]]]}+{CKS[PB[worst[1]]]} gap {eS[worst]:.4f}", flush=True)

    # ---------------- ceilings (Task 2 plug-in, Task 3)
    mrho28 = R28.mean(0); best6 = [max(np.where(CKFAM == f)[0], key=lambda c: mrho28[c]) for f in FAMS6]
    rho6 = mrho28[best6].mean(); rW, rC = np.median(pmed[SAME]), np.median(pmed[~SAME])
    ce = [dict(task="2", quantity="mean rho of the six family bests (" + ", ".join(CKS[c] for c in best6) + ")", estimate=rho6),
          dict(task="2", quantity="median within-family r (Task 1)", estimate=rW), dict(task="2", quantity="median cross-family r (Task 1)", estimate=rC),
          dict(task="2", quantity="rho_inf with median within-family r", estimate=ceil_inf(rho6, rW)),
          dict(task="2", quantity="rho_inf with median cross-family r", estimate=ceil_inf(rho6, rC))]
    fam_of = np.array([next(i for i, f in enumerate(lf.FAMILIES) if m in lf.FAMILIES[f]) for m in MODELS])
    iu = np.triu_indices(95, 1); same95 = (fam_of[:, None] == fam_of[None, :])[iu]
    allr = np.array([P[iu].mean() for P in PMS]); wr = np.array([P[iu][same95].mean() for P in PMS]); cr = np.array([P[iu][~same95].mean() for P in PMS])
    mrho = RHO.mean(1)
    def c3(q, v):
        e, lo, hi = wmean(v); ce.append(dict(task="3", quantity=q, estimate=e, ci_lo=lo, ci_hi=hi, estimate_ci=f4(e, lo, hi))); return e
    rho95 = c3("mean single-model rho, 95 models", mrho); rA = c3(f"mean pairwise r, all {iu[0].size} pairs", allr)
    rC3 = c3(f"mean pairwise r, cross-family pairs ({int((~same95).sum())})", cr); rW3 = c3(f"mean pairwise r, within-family pairs ({int(same95.sum())})", wr)
    bA = (W @ mrho / W.sum(1), W @ allr / W.sum(1))
    for q, fn in [("rho_inf (plug-in, all-pairs r) [primary]", lambda a, r: ceil_inf(a, r)), ("rho at m = 95 (plug-in, all-pairs r)", lambda a, r: ceil_m(a, r, 95))]:
        e = fn(rho95, rA); lo, hi = pci(fn(*bA)); ce.append(dict(task="3", quantity=q, estimate=e, ci_lo=lo, ci_hi=hi, estimate_ci=f4(e, lo, hi)))
    ce.append(dict(task="3", quantity="rho_inf (plug-in, cross-family r)", estimate=ceil_inf(rho95, rC3)))
    ce.append(dict(task="3", quantity="rho_inf (plug-in, within-family r)", estimate=ceil_inf(rho95, rW3)))
    c3("rho_inf per assay, then averaged (all-pairs r)", ceil_inf(mrho, allr)); c3("rho at m = 95 per assay, then averaged (all-pairs r)", ceil_m(mrho, allr, 95))
    lfr = rd(os.path.join(ROOT, "results", "labelfree", "task1_4_heldout.csv")).set_index("rule")
    ss = rd(os.path.join(ROOT, "results", "diversity", "sparse_stack.csv")); bs = rd(os.path.join(ROOT, "results", "diversity", "blocked_splits.csv"))
    for q, (e, lo, hi) in [("observed: plain average of 95 (script 13 b)", lfr.loc["(b) plain average of all models", ["mean", "lo", "hi"]]),
                           ("observed: spectral weights (script 13 c)", lfr.loc["(c) spectral weights (label-free)", ["mean", "lo", "hi"]]),
                           ("observed: best single, chosen on training folds (script 13 a)", lfr.loc["(a) best single model (chosen on training folds)", ["mean", "lo", "hi"]]),
                           ("observed: labeled B2 ridge, k = 48, random splits (script 26)", ss[(ss.k == 48) & (ss.subset == "B2 (95 models)")][["mean_spearman", "ci_lo", "ci_hi"]].iloc[0]),
                           ("observed: labeled B2 ridge, k = 48, blocked splits (script 26)", bs[(bs.split == "blocked") & (bs.method == "B2")][["mean_spearman", "ci_lo", "ci_hi"]].iloc[0])]:
        ce.append(dict(task="3", quantity=q, estimate=float(e), ci_lo=float(lo), ci_hi=float(hi), estimate_ci=f4(float(e), float(lo), float(hi))))
    t3 = pd.DataFrame(ce); t3.to_csv(os.path.join(OUT, "ceiling.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(t_wv[["quantity", "estimate_ci"]].to_string(index=False)); print(t_adj[["step", "r_ci", "gain_ci"]].to_string(index=False))
    print(t2.T.to_string()); print(t3[["quantity", "estimate", "estimate_ci"]].to_string(index=False), flush=True)

    # ---------------- figures
    COL = dict(zip(["ESM-2", "ProGen2", "ProGen3", "RITA", "CARP", "Tranception-noR"], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))  # script 22
    MK = dict(zip(COL, ["o", "s", "D", "^", "v", "P"]))
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
    H = np.full((28, 28), np.nan); H[PA, PB] = pmed; H[PB, PA] = pmed
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad(BG)
    im = ax.imshow(H, cmap=cmap, vmin=np.floor(pmed.min() * 10) / 10, vmax=1.0)
    ax.set_xticks(range(28)); ax.set_yticks(range(28)); ax.set_xticklabels(CKS, rotation=90, fontsize=7); ax.set_yticklabels(CKS, fontsize=7)
    edges = [i for i in range(1, 28) if CKFAM[i] != CKFAM[i - 1]]
    for e in edges: ax.axhline(e - 0.5, color=INK, lw=1); ax.axvline(e - 0.5, color=INK, lw=1)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("median over 216 assays of partial Spearman r (given DMS ranks)")
    ax.set_title("Residual correlation r between checkpoints (family, then size; diagonal blank)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "residual_corr_heatmap.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for f in FAMS6:
        s = t_adj[t_adj.family == f]
        ax.errorbar(s.r, s.crossfam_mean_gain, yerr=[s.crossfam_mean_gain - s.gain_ci_lo, s.gain_ci_hi - s.crossfam_mean_gain],
                    xerr=[s.r - s.r_ci_lo, s.r_ci_hi - s.r], fmt=MK[f], color=COL[f], ms=8, mec=BG, mew=1, elinewidth=0.8, capsize=0, label=f, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("residual correlation r of the two checkpoints (median over assays, 95% clustered CI)")
    ax.set_ylabel("mean paired Spearman gain of the step (crossfam, 95% CI)")
    ax.set_title("Adjacent size steps inside a family: gain vs shared error", loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8, title="family", title_fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "adjacent_gain_vs_r.png"), dpi=150); plt.close(fig)
    print("G12:", g12, "of 6"); print("done", flush=True)

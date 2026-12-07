"""Brief: depth-gated and cross-family blends (ESM-2 650M/15B, ProGen2).

Loading, z-scoring, Spearman and folds copied from 11_contrast.py; the same 5 v2 assay folds (0-4).
Every candidate score is evaluated per assay as Spearman with DMS_score over its parameter grid; thresholds, weights and
model choices are then picked on the 4 training folds only and read off on the held-out fold.
Gate: an assay is 'gated' (gets the blend) if Neff_L < t (task 1) or viral OR Neff_L < t (task 2); otherwise 650M alone.
t candidates: every observed Neff_L value plus +inf (so 'always blend' is a candidate). Ties: first (smallest t, then grid order).
Bootstrap: 2,000 assay resamples, seed 0 (boot_idx = default_rng(0), as in 05-11), folds held fixed.
Usage: python -I 12_gated.py <proteingym_dir> [B=2000]
Writes only into results/gated/ and plots/gated/.
"""
import sys, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool
from itertools import chain

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
LAB = ["8M", "35M", "150M", "650M", "3B", "15B"]
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9]) / 1e9          # billions
PG = ["Progen2_small", "Progen2_medium", "Progen2_base", "Progen2_large", "Progen2_xlarge"]
PLAB = ["small", "medium", "base", "large", "xlarge"]
PC_ = np.array([151e6, 764e6, 764e6, 2.7e9, 6.4e9]) / 1e9
WB = np.round(np.arange(0, 1.0001, 0.05), 2)    # task 1: w*z650 + (1-w)*z15
WX = np.round(np.arange(0, 2.0001, 0.05), 2)    # task 3: z650 + w*zPG_M
W3 = np.round(np.arange(0, 2.0001, 0.1), 1)     # task 3 three-way: z650 + w1*z15 + w2*zPG_M (coarser grid: 21x21x5 cells)
RES_COLS = ["650M", "15B"] + PLAB               # task 4 residual-correlation models
WORKERS = min(8, os.cpu_count() or 1)
R = os.path.join(root, "results", "gated"); P = os.path.join(root, "plots", "gated")


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def rcorr(a, b):
    """Pearson between columns of a (m,p) and vector b (m,) -> (p,)"""
    a = a - a.mean(0); b = b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum())


def spear(blocks, ry):
    """blocks: iterable of (m, p) score blocks, built lazily so only one is in memory"""
    return np.concatenate([rcorr(rankdata(b, axis=0), ry) for b in blocks])


def assay_worker(args):
    Xe, Xp, y = args
    ry = rankdata(y)
    Z = (Xe - Xe.mean(0)) / Xe.std(0); Zp = (Xp - Xp.mean(0)) / Xp.std(0)
    z6, z15 = Z[:, [3]], Z[:, [5]]
    r = spear(chain([Z, Zp, z6 * WB[None, :] + z15 * (1 - WB[None, :])], (z6 + Zp[:, [m]] * WX[None, :] for m in range(5)),
                    (z6 + w1 * z15 + Zp[:, [m]] * W3[None, :] for m in range(5) for w1 in W3)), ry)
    i = 0; out = {}
    out["single"] = r[i:i + 6]; i += 6
    out["p_single"] = r[i:i + 5]; i += 5
    out["blend"] = r[i:i + len(WB)]; i += len(WB)
    out["cross"] = r[i:i + 5 * len(WX)].reshape(5, len(WX)); i += 5 * len(WX)
    out["three"] = r[i:i + 5 * len(W3) * len(W3)].reshape(5, len(W3), len(W3))   # [M, w1, w2]
    # task 4: partial Spearman given DMS = correlation of rank residuals after regressing each model's ranks on DMS ranks
    Rk = rankdata(np.column_stack([Z[:, 3], Z[:, 5], Zp, y]), axis=0); Cm = np.corrcoef(Rk.T)
    ry_ = Cm[:-1, -1]; Pm = (Cm[:-1, :-1] - np.outer(ry_, ry_)) / np.sqrt(np.outer(1 - ry_ ** 2, 1 - ry_ ** 2))
    out["raw_corr"] = Cm[:-1, :-1]; out["res_corr"] = Pm
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)

    # ---------------- data (copied from 11)
    t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
    W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES + PG]
    meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "Neff_L_quartile", "taxon", "coarse_selection_type", "UniProt_ID"]]
    keep = meta.MSA_Neff_L > 0; W, meta = W[keep], meta[keep]
    ids = W.index.to_numpy(); n = len(ids)
    fold = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    d = pd.read_csv(os.path.join(root, "data", "esm2_progen2_scores_subset.csv.gz"), usecols=["DMS_id", "DMS_score"] + SIZES + PG)
    d = d[d.DMS_id.isin(set(ids))]
    assert n == 216 and d.DMS_id.nunique() == n and not d.isna().any().any() and sorted(set(fold)) == [0, 1, 2, 3, 4]
    G_ = {k: v for k, v in d.groupby("DMS_id", sort=False)}
    jobs = [(G_[a][SIZES].to_numpy(float), G_[a][PG].to_numpy(float), G_[a].DMS_score.to_numpy(float)) for a in ids]
    with Pool(WORKERS) as pool: S = pool.map(assay_worker, jobs, chunksize=1)
    A_ = {k: np.array([s[k] for s in S]) for k in S[0]}
    assert np.allclose(A_["single"], W[SIZES].to_numpy(), atol=1e-6) and np.allclose(A_["p_single"], W[PG].to_numpy(), atol=1e-6), "Spearman != per_assay csv"
    assert np.allclose(A_["blend"][:, -1], A_["single"][:, 3]) and np.allclose(A_["blend"][:, 0], A_["single"][:, 5])
    assert np.allclose(A_["cross"][:, :, 0], A_["single"][:, [3]]) and np.allclose(A_["three"][:, :, 0, 0], A_["single"][:, [3]])
    for k, v in A_.items(): assert not np.isnan(v).any(), k
    c11 = pd.read_csv(os.path.join(root, "results", "contrast", "per_assay_heldout.csv")).set_index("DMS_id").loc[ids]
    N = meta.MSA_Neff_L.to_numpy(float); viral = meta.taxon.to_numpy() == "Virus"
    a650, a15 = A_["single"][:, 3], A_["single"][:, 5]
    print("variants:", len(d), " assays:", n, flush=True)

    # ---------------- bootstrap machinery (assay resamples, folds fixed)
    boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    CNT = np.array([np.bincount(b, minlength=n) for b in boot_idx]).astype(float)
    def bmean(x, mask=None):
        m = np.ones(n, bool) if mask is None else mask; w = CNT * m[None, :]; return x[m].mean(), (w @ x) / w.sum(1)
    def dci(x, y):
        pt, bt = bmean(x - y); return pt, ci(bt)[0], ci(bt)[1]

    # ---------------- CV helpers
    TS = np.concatenate([np.unique(N), [np.inf]])
    def cv_plain(grid, cost):
        """grid (n, K) -> held-out (n,), params per assay (n,), chosen cell per fold"""
        g = grid.reshape(n, -1); cs = np.broadcast_to(cost, grid.shape[1:]).ravel(); ho = np.empty(n); pa = np.empty(n); ch = {}
        for k in range(5):
            tr, te = fold != k, fold == k
            j = int(np.argmax(g[tr].mean(0))); ch[k] = j; ho[te] = g[te, j]; pa[te] = cs[j]   # train-only choice
        return ho, pa, ch
    def cv_gate(grid, cost, use_viral):
        """gated: blend cell if gate else 650M; choose (t, cell) jointly on training folds"""
        g = grid.reshape(n, -1); cs = np.broadcast_to(cost, grid.shape[1:]).ravel(); ho = np.empty(n); pa = np.empty(n); ch = {}
        gate_all = (N[None, :] < TS[:, None]) | (viral[None, :] if use_viral else False)       # (nt, n)
        for k in range(5):
            tr, te = fold != k, fold == k; Gt = gate_all[:, tr].astype(float)
            M = (Gt @ g[tr] + ((1 - Gt) @ a650[tr])[:, None]) / tr.sum()                     # train mean for every (t, cell)
            ti, j = np.unravel_index(int(np.argmax(M)), M.shape)
            gt = gate_all[ti]
            chk = np.where(gt[tr], g[tr, j], a650[tr]).mean(); assert abs(chk - M[ti, j]) < 1e-12   # brute-force check of the matrix form
            ho[te] = np.where(gt[te], g[te, j], a650[te]); pa[te] = np.where(gt[te], cs[j], C[3]); ch[k] = (TS[ti], j, int(gt[tr].sum()), int(gt[te].sum()))
        return ho, pa, ch
    cost_b = np.where(WB == 1, C[3], np.where(WB == 0, C[5], C[3] + C[5]))
    cost_x = np.where(WX[None, :] == 0, C[3], C[3] + PC_[:, None])                              # (5, |WX|)
    cost_3 = C[3] + (W3[None, :, None] > 0) * C[5] + (W3[None, None, :] > 0) * PC_[:, None, None]  # (5, |W3|, |W3|)

    def summary(name, ho, pa, extra=None):
        pt, bt = bmean(ho); pp, bp = bmean(pa)
        o = {"rule": name, "mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "mean_params_B": pp, "params_lo": ci(bp)[0], "params_hi": ci(bp)[1]}
        for bn, bv in [("650M", a650), ("blend", hoB)]:
            dd = dci(ho, bv); o.update({f"vs_{bn}": dd[0], f"vs_{bn}_lo": dd[1], f"vs_{bn}_hi": dd[2]})
        return {**o, **(extra or {})}

    hoB, paB, chB = cv_plain(A_["blend"], cost_b)
    print("always-blend w per fold:", {k: WB[j] for k, j in chB.items()}, " mean", hoB.mean(), " 11 (g) mean", c11["(g) z(650M) + w*(z(15B) - z(S))"].mean(), flush=True)

    # ---------------- task 1 / 2: gated 650M/15B blend
    rows, fold_rows = [], []
    gates = {}
    for nm, uv in [("T1 depth-gated blend", False), ("T2 viral-or-shallow gated blend", True)]:
        ho, pa, ch = cv_gate(A_["blend"], cost_b, uv); gates[nm] = (ho, pa)
        for k, (tt, j, ntr, nte) in ch.items():
            fold_rows.append({"rule": nm, "fold": k, "t": tt, "w_650M": WB[j], "n_train_gated": ntr, "n_test_gated": nte, "n_test": int((fold == k).sum())})
        rows.append(summary(nm, ho, pa))
    t12 = pd.DataFrame(rows); dv = dci(gates["T2 viral-or-shallow gated blend"][0], gates["T1 depth-gated blend"][0])
    t12["T2_minus_T1"] = [np.nan, dv[0]]; t12["T2_minus_T1_lo"] = [np.nan, dv[1]]; t12["T2_minus_T1_hi"] = [np.nan, dv[2]]
    t12.to_csv(os.path.join(R, "task1_2_gated_blend.csv"), index=False); pd.DataFrame(fold_rows).to_csv(os.path.join(R, "task1_2_fold_choices.csv"), index=False)
    print(t12.round(4).to_string(index=False)); print(pd.DataFrame(fold_rows).to_string(index=False), flush=True)

    # ---------------- task 3: cross-family
    hoX, paX, chX = cv_plain(A_["cross"], cost_x); ho3, pa3, ch3 = cv_plain(A_["three"], cost_3)
    t3 = pd.DataFrame([summary("T3 z(650M) + w*z(ProGen2 M)", hoX, paX), summary("T3 z(650M) + w1*z(15B) + w2*z(ProGen2 M)", ho3, pa3)])
    t3.to_csv(os.path.join(R, "task3_cross_family.csv"), index=False)
    f3 = []
    for k in range(5):
        mX, wX = np.unravel_index(chX[k], (5, len(WX))); m3, a1, a2 = np.unravel_index(ch3[k], (5, len(W3), len(W3)))
        f3.append({"fold": k, "cross_M": PLAB[mX], "cross_w": WX[wX], "three_M": PLAB[m3], "three_w1_15B": W3[a1], "three_w2_PG": W3[a2]})
    f3 = pd.DataFrame(f3); f3.to_csv(os.path.join(R, "task3_fold_choices.csv"), index=False)
    print(t3.round(4).to_string(index=False)); print(f3.to_string(index=False), flush=True)
    # reference only (not a rule): all-assay mean of each M at its best w
    pd.DataFrame([{"M": PLAB[m], "best_w_all_assays": WX[A_["cross"][:, m].mean(0).argmax()], "mean_at_best_w": A_["cross"][:, m].mean(0).max()} for m in range(5)]).to_csv(
        os.path.join(R, "task3_reference_curve_by_M.csv"), index=False)

    # ---------------- task 4: residual correlations (partial Spearman given DMS)
    t4 = []; med = lambda x: (np.median(x), *ci(np.array([np.median(x[b]) for b in boot_idx])))
    within = A_["res_corr"][:, 0, 1]
    for j in range(1, 7):
        rc, raw = A_["res_corr"][:, 0, j], A_["raw_corr"][:, 0, j]
        m_, lo, hi = med(rc); mr, rlo, rhi = med(raw); o = {"pair": f"650M vs {RES_COLS[j]}", "median_residual_corr": m_, "lo": lo, "hi": hi,
                                                             "median_raw_spearman": mr, "raw_lo": rlo, "raw_hi": rhi}
        if j > 1:
            dd = within - rc; md, dlo, dhi = med(dd); fr, bf = bmean((rc < within).astype(float))
            o.update({"median_diff_within_minus_this": md, "diff_lo": dlo, "diff_hi": dhi, "frac_assays_less_than_within": fr, "frac_lo": ci(bf)[0], "frac_hi": ci(bf)[1]})
        t4.append(o)
    for a_, b_ in [(1, 6), (4, 6), (5, 6)]:  # extra references: 15B vs xlarge (cross), base vs xlarge (within ProGen2), large vs xlarge
        m_, lo, hi = med(A_["res_corr"][:, a_, b_]); t4.append({"pair": f"{RES_COLS[a_]} vs {RES_COLS[b_]} (reference)", "median_residual_corr": m_, "lo": lo, "hi": hi})
    t4 = pd.DataFrame(t4); t4.to_csv(os.path.join(R, "task4_residual_correlations.csv"), index=False); print(t4.round(4).to_string(index=False), flush=True)
    # does lower residual correlation go with a bigger cross-family gain? (descriptive, per assay, M = fold-chosen model)
    mX_assay = np.array([np.unravel_index(chX[f], (5, len(WX)))[0] for f in fold])
    rc_chosen = A_["res_corr"][np.arange(n), 0, 2 + mX_assay]; gX = hoX - a650
    sp_ = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    rb = np.array([sp_(rc_chosen[b], gX[b]) for b in boot_idx])
    pd.DataFrame([{"quantity": "Spearman(residual corr 650M vs chosen ProGen2 M, cross-family held-out gain)", "estimate": sp_(rc_chosen, gX), "lo": ci(rb)[0], "hi": ci(rb)[1]}]).to_csv(
        os.path.join(R, "task4_rescorr_vs_gain.csv"), index=False)

    # ---------------- task 5: gated cross-family (only if task 3 beats 650M)
    beats = t3.vs_650M_lo.iloc[0] > 0
    rules = {"always 650M": (a650, np.full(n, C[3])), "always 15B": (a15, np.full(n, C[5])), "650M+15B blend (w on train)": (hoB, paB),
             "T1 depth-gated blend": gates["T1 depth-gated blend"], "T2 viral-or-shallow gated blend": gates["T2 viral-or-shallow gated blend"],
             "T3 650M + ProGen2 M": (hoX, paX), "T3 650M + 15B + ProGen2 M": (ho3, pa3)}
    if beats:
        hoG, paG, chG = cv_gate(A_["cross"], cost_x, False); rules["T5 depth-gated 650M + ProGen2 M"] = (hoG, paG)
        t5 = pd.DataFrame([summary("T5 depth-gated z(650M) + w*z(ProGen2 M)", hoG, paG, {"vs_T3": dci(hoG, hoX)[0], "vs_T3_lo": dci(hoG, hoX)[1], "vs_T3_hi": dci(hoG, hoX)[2]})])
        f5 = pd.DataFrame([{"fold": k, "t": tt, "M": PLAB[np.unravel_index(j, (5, len(WX)))[0]], "w": WX[np.unravel_index(j, (5, len(WX)))[1]], "n_train_gated": ntr, "n_test_gated": nte}
                           for k, (tt, j, ntr, nte) in chG.items()])
        t5.to_csv(os.path.join(R, "task5_gated_cross_family.csv"), index=False); f5.to_csv(os.path.join(R, "task5_fold_choices.csv"), index=False)
        print(t5.round(4).to_string(index=False)); print(f5.to_string(index=False), flush=True)
    else:
        print("task 3 does not beat 650M (CI includes 0): task 5 skipped", flush=True)
    rules["oracle best single ESM-2 size [upper bound, uses labels]"] = (A_["single"].max(1), np.full(n, C.sum()))

    # ---------------- task 6: Pareto table
    t6 = []
    for k, (ho, pa) in rules.items():
        pt, bt = bmean(ho); t6.append({"rule": k, "mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "mean_params_B": pa.mean(), **dict(zip(["vs_650M", "vs_650M_lo", "vs_650M_hi"], dci(ho, a650)))})
    t6 = pd.DataFrame(t6); elig = ~t6.rule.str.startswith("oracle")
    t6["on_frontier"] = [bool(e) and not ((t6.mean_params_B[elig] <= r.mean_params_B) & (t6["mean"][elig] > r["mean"])).any() for e, (_, r) in zip(elig, t6.iterrows())]
    t6 = t6.sort_values("mean_params_B", kind="stable"); t6.to_csv(os.path.join(R, "task6_pareto.csv"), index=False); print(t6.round(4).to_string(index=False))

    # ---------------- self-check: recompute held-out Spearman end to end from raw scores for 5 assays (T1 and T3)
    ch1 = {r_["fold"]: (r_["t"], r_["w_650M"]) for _, r_ in pd.DataFrame(fold_rows).query("rule == 'T1 depth-gated blend'").iterrows()}
    for a_i in [0, 50, 100, 150, 215]:
        Xe, Xp, y = jobs[a_i]; Z = (Xe - Xe.mean(0)) / Xe.std(0); Zp = (Xp - Xp.mean(0)) / Xp.std(0); k = fold[a_i]
        tt, w_ = ch1[k]; s1 = w_ * Z[:, 3] + (1 - w_) * Z[:, 5] if N[a_i] < tt else Z[:, 3]
        mX, wX = np.unravel_index(chX[k], (5, len(WX))); s3 = Z[:, 3] + WX[wX] * Zp[:, mX]
        sp = lambda s: np.corrcoef(rankdata(s), rankdata(y))[0, 1]
        assert abs(sp(s1) - gates["T1 depth-gated blend"][0][a_i]) < 1e-9 and abs(sp(s3) - hoX[a_i]) < 1e-9, a_i
    print("self-check: T1 and T3 recomputed from raw scores for 5 assays OK")
    pd.DataFrame({"DMS_id": ids, "fold": fold, "Neff_L": N, "viral": viral, **{k: v[0] for k, v in rules.items()}, **{f"params {k}": v[1] for k, v in rules.items()}}).to_csv(
        os.path.join(R, "per_assay_heldout.csv"), index=False)

    # ---------------- figure
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    fr = t6[t6.on_frontier].sort_values("mean_params_B")
    ax.plot(fr.mean_params_B, fr["mean"], "-", color="#1c5cab", lw=1.5, alpha=0.7, label="accuracy-vs-compute frontier", zorder=1)
    for _, r_ in t6.iterrows():
        orc = r_.rule.startswith("oracle"); col = "#1c5cab" if r_.on_frontier else "#52514e"
        ax.errorbar(r_.mean_params_B, r_["mean"], yerr=[[r_["mean"] - r_.lo], [r_.hi - r_["mean"]]], fmt="o", ms=8, capsize=3, color=col,
                    mfc="#ffffff" if orc else col, mec=col, mew=1.5, zorder=3)
    ax.plot([], [], "o", color="#1c5cab", label="on frontier"); ax.plot([], [], "o", color="#52514e", label="off frontier"); ax.plot([], [], "o", mfc="#ffffff", mec="#52514e", label="oracle (uses labels)")
    # numbered points + key (direct text labels collide in the 6-16B cluster)
    SHORT = {"always 650M": "650M alone", "always 15B": "15B alone", "650M+15B blend (w on train)": "650M + 15B blend", "T1 depth-gated blend": "T1 depth-gated 650M/15B blend",
             "T2 viral-or-shallow gated blend": "T2 viral-or-shallow gated blend", "T3 650M + ProGen2 M": "T3 650M + ProGen2-xlarge",
             "T5 depth-gated 650M + ProGen2 M": "T5 depth-gated 650M + ProGen2-xlarge", "T3 650M + 15B + ProGen2 M": "T3 650M + 15B + ProGen2-xlarge",
             "oracle best single ESM-2 size [upper bound, uses labels]": "oracle best single size (uses labels)"}
    OFF = {"T1 depth-gated blend": (-7, 7, "right"), "T2 viral-or-shallow gated blend": (-7, -8, "right"), "T5 depth-gated 650M + ProGen2 M": (-7, 7, "right"), "T3 650M + ProGen2 M": (7, -8, "left")}
    key = []
    for i, (_, r_) in enumerate(t6.iterrows(), 1):
        dx, dy, ha = OFF.get(r_.rule, (7, 7, "left"))
        ax.annotate(str(i), (r_.mean_params_B, r_["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold", va="center", ha=ha, color="#2b2b2b")
        key.append(f"{i}  {SHORT[r_.rule]}  ({r_.mean_params_B:.2f}B, {r_['mean']:.3f})")
    ax.text(0.02, 0.98, chr(10).join(key), transform=ax.transAxes, va="top", ha="left", fontsize=7.5, color="#2b2b2b", bbox=dict(facecolor="#ffffff", edgecolor="#52514e", lw=0.6, alpha=0.95))
    ax.set_ylim(0.395, 0.54); ax.set_xscale("log"); ax.set_xlabel("mean parameters per protein (billions, log scale)"); ax.set_ylabel("mean held-out Spearman (95% CI)")
    ax.grid(alpha=.25, which="both"); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Accuracy vs compute, held-out over 216 assays")
    fig.tight_layout(); fig.savefig(os.path.join(P, "pareto.png"), dpi=150); plt.close(fig)
    print("done")

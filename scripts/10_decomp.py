"""Brief: measure a(k) and b(k) at the variant level.

Per assay: z-score the six ESM-2 score columns across that assay's variants, PCA on the 6x6 correlation matrix.
Loading = corr(size column, PC score) = eigvec * sqrt(eigval).  Sign convention: PC1 loadings sum > 0; PC2 loading(15B) - loading(8M) > 0 (large-model end positive); PC3-PC6 largest |loading| > 0.
Sensitivity (not in brief): the same PC1 on centred, unscaled scores (covariance PCA), each assay divided by its mean PC1 loading.
Size-specific residual r_c = z_c - L_c1 * t1 (t1 = standardised PC1 score); with z-scoring, sd(r_c) = sqrt(1 - L_c1^2) exactly.
Bootstrap: 2,000 assay resamples, seed 0 (boot_idx = default_rng(0), as in 05-09).
Usage: python -I 10_decomp.py <proteingym_dir> [B=2000]
Writes only into results/decomp/ and plots/decomp/.
"""
import sys, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import least_squares

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
LAB = ["8M", "35M", "150M", "650M", "3B", "15B"]
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9]); L10 = np.log10(C)
QLAB = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
QCOL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
V3_BETA = (0.5374, 0.0227, 2.0)  # v3 fit_params.csv: estimate, lo, hi
R = os.path.join(root, "results", "decomp"); P = os.path.join(root, "plots", "decomp")
os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def rcorr(a, b):
    """Pearson between columns of a (m,p) and vector b (m,) -> (p,)"""
    a = a - a.mean(0); b = b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum())


def assay_stats(X, y):
    Z = (X - X.mean(0)) / X.std(0)
    Rm = np.corrcoef(Z.T); lam, V = np.linalg.eigh(Rm); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    for j in range(6):
        flip = V[:, 0].sum() < 0 if j == 0 else (V[5, 1] - V[0, 1] < 0 if j == 1 else V[np.abs(V[:, j]).argmax(), j] < 0)
        if flip: V[:, j] = -V[:, j]
    L = V * np.sqrt(np.clip(lam, 0, None))
    T = Z @ V / np.sqrt(np.clip(lam, 1e-12, None))
    res = Z - L[:, 0][None, :] * T[:, [0]]
    ry = rankdata(y)
    Xc = X - X.mean(0); lc, Vc = np.linalg.eigh(np.cov(Xc.T, bias=True)); v = Vc[:, -1] * (1 if Vc[:, -1].sum() > 0 else -1)
    Lc = v * np.sqrt(lc[-1]); rc = Xc - np.outer(Xc @ v / np.sqrt(lc[-1]), Lc); sc = Lc.mean()
    return {"L1_cov": Lc / sc, "sd_res_cov": rc.std(0) / sc, "share": lam / 6, "L1": L[:, 0], "L2": L[:, 1], "rho_pc": rcorr(rankdata(T, axis=0), ry),
            "sd_res": res.std(0), "rho_res": rcorr(rankdata(res, axis=0), ry), "rho_size": rcorr(rankdata(Z, axis=0), ry),
            "medcorr": np.median(Rm[np.triu_indices(6, 1)]), "n_var": len(y)}


def fit_sat(y):
    """y = A * k/(1+k), k = c/c0; returns A, ln c0, rss"""
    best = None
    for s in np.linspace(np.log(1e5), np.log(1e12), 8):
        r = least_squares(lambda p: p[0] * C / (C + np.exp(p[1])) - y, [max(y.max(), 1e-3), s], bounds=([0, np.log(1e2)], [5, np.log(1e14)]))
        if best is None or r.cost < best.cost: best = r
    return best.x[0], best.x[1], 2 * best.cost


def fit_line(y): b, a = np.polyfit(L10, y, 1); return a, b, ((a + b * L10 - y) ** 2).sum()


def fit_pow(y, lnc0):
    """y = lam * k^beta, k = c/c0, least squares in linear space (start: log-log OLS)"""
    lk = np.log(C) - lnc0; b0, a0 = np.polyfit(lk, np.log(y), 1)
    r = least_squares(lambda p: np.exp(p[0] + p[1] * lk) - y, [a0, b0])
    return np.exp(r.x[0]), r.x[1], 2 * r.cost


def r2(rss, y): return 1 - rss / ((y - y.mean()) ** 2).sum()


def fits(Lm, Sm):
    A, lc0, rs = fit_sat(Lm); a, b, rl = fit_line(Lm); rc = ((Lm - Lm.mean()) ** 2).sum()
    lam, beta, rp = fit_pow(Sm, lc0)
    up = slice(3, 6); lk = np.log(C[up]) - lc0; bu = np.polyfit(lk, np.log(Sm[up]), 1)[0]  # rising arm 650M-15B, log-log slope
    return {"beta_650M_15B": bu, "A": A, "ln_c0": lc0, "c0": np.exp(lc0), "R2_sat": r2(rs, Lm), "R2_line": r2(rl, Lm), "R2_const": 0.0,
            "rss_sat": rs, "rss_line": rl, "rss_const": rc, "line_a": a, "line_slope": b, "const": Lm.mean(),
            "frac_of_A_at_15B": C[-1] / (C[-1] + np.exp(lc0)), "frac_of_A_at_8M": C[0] / (C[0] + np.exp(lc0)),
            "lambda": lam, "beta": beta, "R2_pow": r2(rp, Sm)}


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

    # ---------------- data
    t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
    t = t[t.family == "ESM2"]
    W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES]
    meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "Neff_L_quartile"]]
    keep = meta.MSA_Neff_L > 0; W, meta = W[keep], meta[keep]
    ids = W.index.to_numpy(); n = len(ids); Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
    d = pd.read_csv(os.path.join(root, "data", "esm2_progen2_scores_subset.csv.gz"), usecols=["DMS_id", "DMS_score"] + SIZES)
    d = d[d.DMS_id.isin(set(ids))]
    assert n == 216 and d.DMS_id.nunique() == n and not d.isna().any().any()
    G = {k: v for k, v in d.groupby("DMS_id", sort=False)}
    S = [assay_stats(G[a][SIZES].to_numpy(float), G[a].DMS_score.to_numpy(float)) for a in ids]
    A_ = {k: np.array([s[k] for s in S]) for k in S[0]}
    assert np.allclose(A_["rho_size"], W.to_numpy(), atol=1e-6), "variant-level Spearman != per_assay csv"
    assert np.allclose(A_["sd_res"], np.sqrt(1 - A_["L1"] ** 2), atol=1e-8)
    print("variants:", len(d), " assays:", n, flush=True)
    per = pd.DataFrame({"DMS_id": ids, "quartile": np.array(QLAB)[Q], "n_variants": A_["n_var"], "median_pairwise_corr": A_["medcorr"],
                        **{f"share_PC{j+1}": A_["share"][:, j] for j in range(6)}, **{f"L1_{LAB[c]}": A_["L1"][:, c] for c in range(6)},
                        **{f"L2_{LAB[c]}": A_["L2"][:, c] for c in range(6)}, **{f"rho_PC{j+1}": A_["rho_pc"][:, j] for j in range(6)},
                        **{f"sdres_{LAB[c]}": A_["sd_res"][:, c] for c in range(6)}, **{f"rhores_{LAB[c]}": A_["rho_res"][:, c] for c in range(6)},
                        **{f"rho_{LAB[c]}": A_["rho_size"][:, c] for c in range(6)}})
    per.to_csv(os.path.join(R, "per_assay_decomposition.csv"), index=False)

    # ---------------- bootstrap machinery
    boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    CNT = np.array([np.bincount(b, minlength=n) for b in boot_idx]).astype(float)
    STRATA = [("all", np.ones(n, bool))] + [(QLAB[q], Q == q) for q in range(4)]
    def bmean(X, mask):  # X (n,) or (n,p) -> point, (B,) or (B,p)
        w = CNT * mask[None, :]; return X[mask].mean(0), (w @ X) / w.sum(1, keepdims=True) if X.ndim == 2 else (w @ X) / w.sum(1)
    def row(label, pt, bt, **kw): lo, hi = ci(bt); return {"quantity": label, "estimate": pt, "lo": lo, "hi": hi, **kw}

    # ---------------- task 1: shared factor
    t1 = []
    for sn, m in STRATA:
        pt, bt = bmean(A_["share"], m)
        for j in range(6): t1.append(row(f"share PC{j+1}", pt[j], bt[:, j], stratum=sn))
        pt, bt = bmean(A_["L1"], m)
        for c in range(6): t1.append(row(f"PC1 loading {LAB[c]}", pt[c], bt[:, c], stratum=sn))
        mc = A_["medcorr"][m]; bmc = np.array([np.median(A_["medcorr"][b[m[b]]]) for b in boot_idx])
        t1.append(row("median pairwise corr (median over assays)", np.median(mc), bmc, stratum=sn))
        pt, bt = bmean(A_["medcorr"], m); t1.append(row("median pairwise corr (mean over assays)", pt, bt, stratum=sn))
    t1 = pd.DataFrame(t1); t1.to_csv(os.path.join(R, "task1_shared_factor.csv"), index=False)
    print(t1[t1.stratum == "all"].round(4).to_string(index=False)); print(t1[t1.quantity.str.startswith("median")].round(4).to_string(index=False))

    # ---------------- task 2: which component carries fitness
    absr = np.abs(A_["rho_pc"])
    t2 = []
    pt, bt = bmean(A_["rho_pc"], np.ones(n, bool)); pa, ba = bmean(absr, np.ones(n, bool))
    for j in range(6):
        t2.append({"component": f"PC{j+1}", "mean_rho": pt[j], "lo": ci(bt[:, j])[0], "hi": ci(bt[:, j])[1], "mean_abs_rho": pa[j], "abs_lo": ci(ba[:, j])[0], "abs_hi": ci(ba[:, j])[1],
                   "n_assays_absrho_gt_PC1": int((absr[:, j] > absr[:, 0]).sum()) if j else np.nan})
    any_gt = (absr[:, 1:] > absr[:, [0]]).any(1)
    t2.append({"component": "any of PC2-PC6 > PC1 (|rho|)", "mean_rho": any_gt.mean(), "lo": ci(CNT @ any_gt / n)[0], "hi": ci(CNT @ any_gt / n)[1], "n_assays_absrho_gt_PC1": int(any_gt.sum())})
    mx = absr[:, 1:].max(1); pm, bm = bmean(mx, np.ones(n, bool))
    t2.append({"component": "max |rho| over PC2-PC6", "mean_abs_rho": pm, "abs_lo": ci(bm)[0], "abs_hi": ci(bm)[1]})
    t2 = pd.DataFrame(t2); t2.to_csv(os.path.join(R, "task2_components_vs_DMS.csv"), index=False)
    print(t2.round(4).to_string(index=False))

    # ---------------- tasks 3-5: curves and fits, overall and per quartile
    curves, fitrows, FB = [], [], {}
    for sn, m in STRATA:
        Lp, Lb = bmean(A_["L1"], m); Sp, Sb = bmean(A_["sd_res"], m); Rp, Rb = bmean(A_["rho_res"], m)
        f0 = fits(Lp, Sp); fb = pd.DataFrame([fits(Lb[b], Sb[b]) for b in range(B)]); FB[sn] = (fb, Lb, Sb)
        for c in range(6):
            pred_sat = f0["A"] * C[c] / (C[c] + f0["c0"]); pred_line = f0["line_a"] + f0["line_slope"] * L10[c]
            curves.append({"stratum": sn, "size": LAB[c], "n_params": C[c], "PC1_loading": Lp[c], "L_lo": ci(Lb[:, c])[0], "L_hi": ci(Lb[:, c])[1],
                           "fit_sat": pred_sat, "resid_sat": Lp[c] - pred_sat, "fit_line": pred_line, "resid_line": Lp[c] - pred_line, "resid_const": Lp[c] - f0["const"],
                           "sd_resid": Sp[c], "sd_lo": ci(Sb[:, c])[0], "sd_hi": ci(Sb[:, c])[1], "fit_pow": f0["lambda"] * (C[c] / f0["c0"]) ** f0["beta"],
                           "rho_resid_DMS": Rp[c], "rr_lo": ci(Rb[:, c])[0], "rr_hi": ci(Rb[:, c])[1]})
        for k, v in f0.items():
            fitrows.append({"stratum": sn, "param": k, "estimate": v, "lo": ci(fb[k].to_numpy())[0], "hi": ci(fb[k].to_numpy())[1]})
        fitrows.append({"stratum": sn, "param": "boot_frac_sat_beats_line (rss)", "estimate": (fb.rss_sat < fb.rss_line).mean()})
        fitrows.append({"stratum": sn, "param": "boot_frac_c0_at_bound", "estimate": ((fb.ln_c0 <= np.log(1e2) + 0.01) | (fb.ln_c0 >= np.log(1e14) - 0.01)).mean()})
        d315 = Lb[:, 5] - Lb[:, 4]; fitrows.append({"stratum": sn, "param": "loading 15B - 3B", "estimate": Lp[5] - Lp[4], "lo": ci(d315)[0], "hi": ci(d315)[1]})
        d68 = Lb[:, 5] - Lb[:, 3]; fitrows.append({"stratum": sn, "param": "loading 15B - 650M", "estimate": Lp[5] - Lp[3], "lo": ci(d68)[0], "hi": ci(d68)[1]})
    curves, fitrows = pd.DataFrame(curves), pd.DataFrame(fitrows)
    curves.to_csv(os.path.join(R, "task3_4_curves.csv"), index=False); fitrows.to_csv(os.path.join(R, "task3_4_fits.csv"), index=False)
    print(curves.round(4).to_string(index=False)); print(fitrows.round(4).to_string(index=False))

    # sensitivity (not in brief): covariance PCA, loading = a(k) up to one scale per assay
    sens = []
    for sn, m in STRATA:
        Lp, Lb = bmean(A_["L1_cov"], m); Sp, Sb = bmean(A_["sd_res_cov"], m)
        f0 = fits(Lp, Sp); fb = pd.DataFrame([fits(Lb[b], Sb[b]) for b in range(B)])
        for c in range(6):
            sens.append({"stratum": sn, "item": f"cov-PCA PC1 loading / assay mean {LAB[c]}", "estimate": Lp[c], "lo": ci(Lb[:, c])[0], "hi": ci(Lb[:, c])[1]})
            sens.append({"stratum": sn, "item": f"cov-PCA residual sd / assay mean loading {LAB[c]}", "estimate": Sp[c], "lo": ci(Sb[:, c])[0], "hi": ci(Sb[:, c])[1]})
        for k in ["A", "c0", "R2_sat", "R2_line", "beta", "R2_pow", "beta_650M_15B"]:
            sens.append({"stratum": sn, "item": f"fit {k}", "estimate": f0[k], "lo": ci(fb[k].to_numpy())[0], "hi": ci(fb[k].to_numpy())[1]})
        sens.append({"stratum": sn, "item": "boot_frac_sat_beats_line (rss)", "estimate": (fb.rss_sat < fb.rss_line).mean()})
        d = Lb[:, 5] - Lb[:, 4]; sens.append({"stratum": sn, "item": "loading 15B - 3B", "estimate": Lp[5] - Lp[4], "lo": ci(d)[0], "hi": ci(d)[1]})
    sens = pd.DataFrame(sens); sens.to_csv(os.path.join(R, "sensitivity_covariance_pca.csv"), index=False)
    print(sens[sens.stratum == "all"].round(4).to_string(index=False))

    # task 5: Q4 - Q1 differences, residual variance by quartile
    t5 = []
    q1, q4 = (Q == 0), (Q == 3)
    for key, nm in [("L1", "PC1 loading"), ("sd_res", "sd of size-specific residual"), ("rho_res", "Spearman(residual, DMS)")]:
        p1, b1 = bmean(A_[key], q1); p4, b4 = bmean(A_[key], q4)
        for c in range(6): t5.append(row(f"{nm} {LAB[c]}: Q4 - Q1", p4[c] - p1[c], b4[:, c] - b1[:, c]))
    for prm in ["A", "ln_c0", "beta", "lambda", "R2_sat"]:
        t5.append(row(f"fit {prm}: Q4 - Q1", fitrows.query(f"stratum == '{QLAB[3]}' and param == '{prm}'").estimate.iloc[0] - fitrows.query(f"stratum == '{QLAB[0]}' and param == '{prm}'").estimate.iloc[0],
                      FB[QLAB[3]][0][prm].to_numpy() - FB[QLAB[0]][0][prm].to_numpy()))
    out1 = 1 - A_["share"][:, 0]; out12 = 1 - A_["share"][:, 0] - A_["share"][:, 1]
    for nm, v in [("variance outside PC1", out1), ("variance outside PC1+PC2", out12)]:
        for sn, m in STRATA: pt, bt = bmean(v, m); t5.append(row(nm, pt, bt, stratum=sn))
        p1, b1 = bmean(v, q1); p4, b4 = bmean(v, q4); t5.append(row(f"{nm}: Q4 - Q1", p4 - p1, b4 - b1))
    lnN = np.log10(meta.MSA_Neff_L.to_numpy()); X_ = np.column_stack([np.ones(n), lnN])
    for nm, v in [("slope of variance outside PC1 per decade Neff_L", out1), ("slope of variance outside PC1+PC2 per decade Neff_L", out12)]:
        est = np.linalg.lstsq(X_, v, rcond=None)[0][1]; bt = np.array([np.linalg.lstsq(X_[b], v[b], rcond=None)[0][1] for b in boot_idx]); t5.append(row(nm, est, bt))
    t5 = pd.DataFrame(t5); t5.to_csv(os.path.join(R, "task5_depth.csv"), index=False)
    print(t5.round(4).to_string(index=False))

    # ---------------- task 6: predict per-assay Spearman from the decomposition
    act = A_["rho_size"]; rp1 = A_["rho_pc"][:, [0]]
    Lq = np.array([A_["L1"][Q == q].mean(0) for q in range(4)])
    f_all = fitrows[fitrows.stratum == "all"].set_index("param").estimate
    a_fit = f_all["A"] * C / (C + f_all["c0"])
    preds = {"(a) per-assay loading x rho(PC1, DMS)  [fitness only via shared factor]": A_["L1"] * rp1,
             "(b) quartile-mean loading x rho(PC1, DMS)": Lq[Q] * rp1,
             "(c) fitted a(k) = A k/(1+k) (all assays) x rho(PC1, DMS)": a_fit[None, :] * rp1,
             "(d) full reconstruction: loading x rho(PC1) + sd_res x rho(residual)  [pipeline check]": A_["L1"] * rp1 + A_["sd_res"] * A_["rho_res"]}
    t6 = []
    for nm, pr in preds.items():
        ae = np.abs(pr - act); rb = np.array([np.corrcoef(pr[b].ravel(), act[b].ravel())[0, 1] for b in boot_idx]); mb = CNT @ ae.mean(1) / n
        bias = pr - act; bb = CNT @ bias.mean(1) / n
        t6.append({"prediction": nm, "pearson_r": np.corrcoef(pr.ravel(), act.ravel())[0, 1], "r_lo": ci(rb)[0], "r_hi": ci(rb)[1],
                   "MAE": ae.mean(), "MAE_lo": ci(mb)[0], "MAE_hi": ci(mb)[1], "mean_bias": bias.mean(), "bias_lo": ci(bb)[0], "bias_hi": ci(bb)[1],
                   "pred_argmax_size_matches_actual": (pr.argmax(1) == act.argmax(1)).mean()})
    t6 = pd.DataFrame(t6); t6.to_csv(os.path.join(R, "task6_sanity_vs_assay_level.csv"), index=False)
    print(t6.round(4).to_string(index=False))

    # ---------------- figures
    cv = curves[curves.stratum == "all"]; fa = fitrows[fitrows.stratum == "all"].set_index("param").estimate
    xg = np.linspace(np.log10(5e6), np.log10(2.5e10), 200); cg = 10 ** xg
    col = "#1c5cab"
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(xg, np.full_like(xg, fa["const"]), "-", color="#52514e", alpha=0.35, lw=1.5, label=f"constant (R² = 0)")
    ax.plot(xg, fa["line_a"] + fa["line_slope"] * xg, "--", color="#52514e", alpha=0.45, lw=1.5, label=f"straight line in log10 c (R² = {fa['R2_line']:.3f})")
    ax.plot(xg, fa["A"] * cg / (cg + fa["c0"]), "-", color=col, lw=2.2, label=f"A·k/(1+k), A = {fa['A']:.3f}, c0 = {fa['c0']:.3g} (R² = {fa['R2_sat']:.3f})")
    ax.errorbar(L10, cv.PC1_loading, yerr=[cv.PC1_loading - cv.L_lo, cv.L_hi - cv.PC1_loading], fmt="o", color=col, ms=8, mec="#ffffff", mew=1.2, capsize=3, label="mean PC1 loading, 216 assays (95% CI)")
    ax.set_xticks(L10); ax.set_xticklabels(LAB); ax.set_xlabel("ESM-2 size (parameters, log scale)"); ax.set_ylabel("PC1 loading = corr(size scores, PC1)")
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Measured a(k): loading of each ESM-2 size on the shared factor")
    fig.tight_layout(); fig.savefig(os.path.join(P, "measured_a_of_k.png"), dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    a1.plot(xg, fa["lambda"] * (cg / fa["c0"]) ** fa["beta"], "-", color=col, lw=2, label=f"λ·k^β, β = {fa['beta']:.3f} (R² = {fa['R2_pow']:.3f})")
    a1.errorbar(L10, cv.sd_resid, yerr=[cv.sd_resid - cv.sd_lo, cv.sd_hi - cv.sd_resid], fmt="o", color=col, ms=8, mec="#ffffff", mew=1.2, capsize=3, label="mean sd of size-specific residual (95% CI)")
    a1.set_xticks(L10); a1.set_xticklabels(LAB); a1.set_xlabel("ESM-2 size (log scale)"); a1.set_ylabel("sd of residual after removing PC1")
    a1.grid(alpha=.25); a1.legend(fontsize=8); a1.set_title("Measured b(k) (up to scale)")
    r1 = t2.iloc[0]
    a2.axhspan(r1.lo, r1.hi, color="#52514e", alpha=0.12, lw=0); a2.axhline(r1.mean_rho, color="#52514e", lw=1.5, label=f"PC1 score ({r1.mean_rho:.3f})")
    a2.axhline(0, color="#52514e", lw=0.8, alpha=0.6)
    a2.errorbar(L10, cv.rho_resid_DMS, yerr=[cv.rho_resid_DMS - cv.rr_lo, cv.rr_hi - cv.rho_resid_DMS], fmt="o", color=col, ms=8, mec="#ffffff", mew=1.2, capsize=3, label="size-specific residual (95% CI)")
    a2.set_xticks(L10); a2.set_xticklabels(LAB); a2.set_xlabel("ESM-2 size (log scale)"); a2.set_ylabel("mean Spearman with DMS_score")
    a2.grid(alpha=.25); a2.legend(fontsize=8, loc="center right"); a2.set_title("Fitness signal in each component")
    fig.tight_layout(); fig.savefig(os.path.join(P, "measured_b_of_k.png"), dpi=150); plt.close(fig)
    print("done")

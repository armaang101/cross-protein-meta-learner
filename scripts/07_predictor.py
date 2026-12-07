"""Deliverable: calibrated performance predictor  (MSA_Neff_L, ESM-2 size) -> expected per-assay Spearman + 90% band.

Validation and packaging only. Data, folds, model and fitter are imported from 05_theory_fit_v3.py (05 untouched),
and its full-data fits and CV fold fits are re-created with 05's seeds and asserted equal to results/theory_fit_v3/.
Models: "g0" = gamma fixed at 0 (k = c/c0, s = s0 N^-eta), "v3" = six-parameter v3.
90% band = prediction + 5%/95% quantiles of the training residuals (per CV fold; full data for the packaged table).
Usage: python -I 07_predictor.py <proteingym_dir> [B=2000] [workers]
Writes only into results/predictor/ and plots/predictor/.
"""
import sys, os, time, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from multiprocessing import Pool

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
_spec = importlib.util.spec_from_file_location("v3fit", os.path.join(root, "scripts", "05_theory_fit_v3.py"))
v3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v3)

KINDS = ("g0", "v3")
MLAB = {"g0": "gamma-free (5 params)", "v3": "v3 (6 params)"}
C_EXT = np.r_[v3.C, 50e9, 100e9]; LAB_EXT = v3.LAB + ["50B", "100B"]


def pred_grid(kind, TH, lnNg, lnCg):
    """param draws TH (m, p) -> predicted Spearman (m, len(lnNg), len(lnCg))"""
    out = []
    for th in np.atleast_2d(TH):
        g, lc0, lq, b, ls = v3.unpack(kind, th)
        out.append(v3.rho_s_of_lnk(lnCg[None, :] - lc0 + g * lnNg[:, None], lq, ls(lnNg, 0)[:, None], b))
    return np.array(out)


def predict_spearman(neff_l, n_params, kind, th, band):
    """The predictor: expected per-assay Spearman for MSA_Neff_L=neff_l and an ESM-2 with n_params, plus its 90% band."""
    m = pred_grid(kind, th, np.log(np.atleast_1d(neff_l)), np.log(np.atleast_1d(n_params)))[0]
    return m, m + band[0], m + band[1]


def cstar_all(kind, th): return np.exp([v3.ln_cstar(kind, th, l) for l in v3.lnN])


def g0_boot_worker(args):
    b, idx, x_full = args
    x, rmse, st, nw = v3.fit("g0", idx, np.random.default_rng([0, 7 * 10 ** 6, b]), extra=[x_full])
    return np.r_[b, x, rmse, st, nw[0], nw[1]], cstar_all("g0", x)


def cstar_worker(th): return cstar_all("v3", th)


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 2)
    R = os.path.join(root, "results", "predictor"); P = os.path.join(root, "plots", "predictor"); V3R = os.path.join(root, "results", "theory_fit_v3")
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
    t0 = time.time()
    Y, n, ALL, Q, Nraw, lnN, lnC, C, ids, FOLD = v3.Y, v3.n, v3.ALL, v3.Q, v3.Nraw, v3.lnN, v3.lnC, v3.C, v3.ids, v3.FOLD
    taxon = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv")).drop_duplicates("DMS_id").set_index("DMS_id").loc[ids, "taxon"].to_numpy()
    TAXA = sorted(set(taxon))

    # ---------------- full-data fits, same seeds as 05; must equal 05's CSV
    full = {k: v3.fit(k, ALL, np.random.default_rng([0, 10 ** 6, list(v3.NAMES).index(k)])) for k in KINDS}
    old = pd.read_csv(os.path.join(V3R, "fit_params.csv"))
    for k in KINDS:
        assert np.allclose(full[k][0], old[(old.model == k) & (old.param != "rmse")].estimate.to_numpy(), atol=1e-6), k
    TH = {k: full[k][0] for k in KINDS}

    # ---------------- bootstrap: same assay resamples as 05; v3 draws read from 05, g0 draws new
    boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    D3 = pd.read_csv(os.path.join(V3R, "bootstrap_draws_v3.csv")).iloc[:B]
    with Pool(WORKERS) as pool:
        r = pool.map(g0_boot_worker, [(b, boot_idx[b], TH["g0"]) for b in range(B)], chunksize=4)
        cs3 = pool.map(cstar_worker, list(D3[v3.NAMES["v3"]].to_numpy()), chunksize=8)
    print(f"boot done {time.time()-t0:.0f}s", flush=True)
    Dg = pd.DataFrame([a for a, _ in r], columns=["draw"] + v3.NAMES["g0"] + ["rmse", "status", "n_starts_within_1pct", "n_starts_within_0.1pct"])
    Dg.to_csv(os.path.join(R, "bootstrap_draws_g0.csv"), index=False)
    DR = {"g0": Dg, "v3": D3}
    CS = {"g0": np.array([c for _, c in r]), "v3": np.array(cs3)}  # (B, n) c* per assay per draw
    CS_full = {k: cstar_all(k, TH[k]) for k in KINDS}

    # ---------------- task 6a: parameters, RMSE, c* per quartile
    def at_bound(v, p):
        lo, hi = v3.BND.get(p, (-20, 20)); tol = v3.BTOL.get(p, 0.5); return (v <= lo + tol) | (v >= hi - tol)
    prow, srow, crow = [], [], []
    for k in KINDS:
        th, rmse, st, nw = full[k]; D = DR[k]
        ab = pd.DataFrame({p: at_bound(D[p].to_numpy(), p) for p in v3.NAMES[k]})
        for j, p in enumerate(v3.NAMES[k] + ["rmse"]):
            est = th[j] if p != "rmse" else rmse; lo, hi = ci(D[p].to_numpy())
            rec = {"model": k, "param": p, "estimate": est, "lo": lo, "hi": hi, "boot_frac_at_bound": ab[p].mean() if p in ab else np.nan}
            if p.startswith("ln_"): rec.update(natural=p[3:], nat_estimate=np.exp(est), nat_lo=np.exp(lo), nat_hi=np.exp(hi))
            prow.append(rec)
        srow.append({"model": k, "full_fit_starts_within_1pct": nw[0], "full_fit_starts_within_0.1pct": nw[1], "boot_frac_any_param_at_bound": ab.any(axis=1).mean(),
                     "boot_median_within_0.1pct": D["n_starts_within_0.1pct"].median(), "boot_status_counts": str(D.status.value_counts().to_dict())})
        Xb = D[v3.NAMES[k]].to_numpy()
        for q in range(4):
            Nm = np.median(Nraw[Q == q]); lc = v3.ln_cstar(k, th, np.log(Nm)); lcb = np.array([v3.ln_cstar(k, x, np.log(Nm)) for x in Xb])
            crow.append({"model": k, "quartile": v3.QLAB[q], "median_N": Nm, "cstar": np.exp(lc), "cstar_lo": np.exp(ci(lcb)[0]), "cstar_hi": np.exp(ci(lcb)[1]),
                         "boot_frac_in_8M_15B": ((lcb >= lnC[0]) & (lcb <= lnC[-1])).mean(), "nearest_size": v3.LAB[int(np.abs(lnC - lc).argmin())]})
    params, fsum, cq = pd.DataFrame(prow), pd.DataFrame(srow), pd.DataFrame(crow)
    params.to_csv(os.path.join(R, "fit_params.csv"), index=False); fsum.to_csv(os.path.join(R, "fit_summary.csv"), index=False)
    cq.to_csv(os.path.join(R, "cstar_per_quartile.csv"), index=False)

    # ---------------- CV (v2/v3 folds): model refits with 05's seeds, baselines, 90% bands from training residuals
    METH = KINDS + ("global_mean", "per_size_mean", "lookup_quartile_size")
    PR = {m: np.zeros((n, 6)) for m in METH}; LO = {m: np.zeros((n, 6)) for m in METH}; HI = {m: np.zeros((n, 6)) for m in METH}
    shallow15 = np.zeros(n, bool); fold_rows = []

    def put(m, test, pte, res):
        q05, q95 = np.quantile(res, [0.05, 0.95]); PR[m][test] = pte; LO[m][test] = pte + q05; HI[m][test] = pte + q95
        return q05, q95
    for f in range(5):
        test, train = ALL[FOLD == f], ALL[FOLD != f]; nt = len(test)
        rec = {"fold": f, "n_test": nt}
        for k in KINDS:
            th = v3.fit(k, train, np.random.default_rng([0, 2 * 10 ** 6, f, v3.CV_KINDS.index(k)]))[0]
            band = put(k, test, v3.predict(k, th, test), Y[train] - v3.predict(k, th, train))
            rec.update({f"{p}_{k}": v for p, v in zip(v3.NAMES[k], th)}); rec[f"band_{k}"] = f"{band[0]:.4f},{band[1]:.4f}"
        gm = Y[train].mean(); put("global_mean", test, np.full((nt, 6), gm), Y[train] - gm)
        sm = Y[train].mean(0); put("per_size_mean", test, np.tile(sm, (nt, 1)), Y[train] - sm)
        edges = np.quantile(Nraw[train], [0.25, 0.5, 0.75])
        qtr, qte = np.searchsorted(edges, Nraw[train], side="right"), np.searchsorted(edges, Nraw[test], side="right")
        cell = np.array([Y[train][qtr == q].mean(0) for q in range(4)])
        put("lookup_quartile_size", test, cell[qte], Y[train] - cell[qtr])
        shallow15[test] = Nraw[test] <= edges[0]; rec["train_Q1_cutoff_Neff_L"] = edges[0]
        fold_rows.append(rec)
    pd.DataFrame(fold_rows).to_csv(os.path.join(R, "cv_fold_fits.csv"), index=False)
    cvold = pd.read_csv(os.path.join(V3R, "cv_heldout_predictions.csv"))
    for k in KINDS:
        assert np.allclose(PR[k], cvold.pivot(index="DMS_id", columns="model_size", values=f"pred_{k}").loc[ids, v3.SIZES].to_numpy(), atol=1e-9), k
    long = pd.DataFrame({"DMS_id": np.repeat(ids, 6), "fold": np.repeat(FOLD, 6), "quartile": np.repeat(np.array(v3.QLAB)[Q], 6), "taxon": np.repeat(taxon, 6),
                         "MSA_Neff_L": np.repeat(Nraw, 6), "model_size": np.tile(v3.SIZES, n), "actual": Y.ravel(),
                         **{f"{s}_{m}": d[m].ravel() for m in METH for s, d in (("pred", PR), ("lo90", LO), ("hi90", HI))}})
    long.to_csv(os.path.join(R, "cv_heldout_predictions.csv"), index=False)

    # ---------------- tasks 1-2: calibration metrics + baselines (bootstrap over assays, all 6 sizes kept together)
    bi = np.random.default_rng([0, 8 * 10 ** 6]).integers(0, n, (B, n))
    AE = {m: np.abs(PR[m] - Y) for m in METH}; COV = {m: (Y >= LO[m]) & (Y <= HI[m]) for m in METH}

    def corr(m, idx):
        p, y = PR[m][idx].ravel(), Y[idx].ravel(); return np.corrcoef(p, y)[0, 1], spearmanr(p, y)[0]
    mae_b = {m: AE[m].mean(1)[bi].mean(1) for m in METH}
    met = []
    for m in METH:
        cb = np.array([corr(m, i) for i in bi]); pr_, sr_ = corr(m, ALL); cov_b = COV[m].mean(1)[bi].mean(1)
        rec = {"method": m, "pearson_r": pr_, "pearson_lo": ci(cb[:, 0])[0], "pearson_hi": ci(cb[:, 0])[1],
               "spearman_rho": sr_, "spearman_lo": ci(cb[:, 1])[0], "spearman_hi": ci(cb[:, 1])[1],
               "MAE": AE[m].mean(), "MAE_lo": ci(mae_b[m])[0], "MAE_hi": ci(mae_b[m])[1],
               "coverage90": COV[m].mean(), "cov_lo": ci(cov_b)[0], "cov_hi": ci(cov_b)[1]}
        for k in KINDS:
            d = mae_b[k] - mae_b[m]
            rec.update({f"MAE_{k}_minus_this": AE[k].mean() - AE[m].mean(), f"diff_{k}_lo": ci(d)[0], f"diff_{k}_hi": ci(d)[1], f"frac_assays_{k}_better": (AE[k].mean(1) < AE[m].mean(1)).mean()})
        met.append(rec)
    met = pd.DataFrame(met); met.to_csv(os.path.join(R, "calibration_metrics.csv"), index=False)
    dg = mae_b["g0"] - mae_b["v3"]
    PRIMARY = "v3" if ci(dg)[0] > 0 else "g0"  # task 6 rule: keep v3 only if g0 is worse beyond its CI
    SECOND = "v3" if PRIMARY == "g0" else "g0"
    pd.DataFrame([{"primary": PRIMARY, "MAE_g0_minus_v3": AE["g0"].mean() - AE["v3"].mean(), "lo": ci(dg)[0], "hi": ci(dg)[1]}]).to_csv(os.path.join(R, "primary_choice.csv"), index=False)

    brk = []
    for k in KINDS:
        for q in range(4):
            M = Q[bi] == q; d = (AE[k].mean(1)[bi] * M).sum(1) / M.sum(1); cv_ = (COV[k].mean(1)[bi] * M).sum(1) / M.sum(1)
            brk.append({"model": k, "by": "quartile", "level": v3.QLAB[q], "n_pairs": int((Q == q).sum() * 6), "MAE": AE[k][Q == q].mean(), "MAE_lo": ci(d)[0], "MAE_hi": ci(d)[1],
                        "coverage90": COV[k][Q == q].mean(), "cov_lo": ci(cv_)[0], "cov_hi": ci(cv_)[1]})
        for j in range(6):
            d = AE[k][:, j][bi].mean(1); cv_ = COV[k][:, j][bi].mean(1)
            brk.append({"model": k, "by": "size", "level": v3.LAB[j], "n_pairs": n, "MAE": AE[k][:, j].mean(), "MAE_lo": ci(d)[0], "MAE_hi": ci(d)[1],
                        "coverage90": COV[k][:, j].mean(), "cov_lo": ci(cv_)[0], "cov_hi": ci(cv_)[1]})
    brk = pd.DataFrame(brk); brk.to_csv(os.path.join(R, "calibration_breakdown.csv"), index=False)

    # ---------------- task 3: upgrade decision 15B vs 650M (held-out)
    ga = Y[:, 5] - Y[:, 3]; truth = ga > 0
    up = []
    for k in KINDS:
        gp = PR[k][:, 5] - PR[k][:, 3]; call = gp > 0; ok = call == truth
        rb = np.array([np.corrcoef(gp[i], ga[i])[0, 1] for i in bi]); sb = np.array([spearmanr(gp[i], ga[i])[0] for i in bi])
        acc_b, no_b, yes_b = ok[bi].mean(1), (~truth)[bi].mean(1), truth[bi].mean(1)
        with np.errstate(invalid="ignore"): gy_b = (ga[bi] * call[bi]).sum(1) / call[bi].sum(1)
        up.append({"model": k, "pearson_pred_vs_actual_gain": np.corrcoef(gp, ga)[0, 1], "pearson_lo": ci(rb)[0], "pearson_hi": ci(rb)[1],
                   "spearman_pred_vs_actual_gain": spearmanr(gp, ga)[0], "spearman_lo": ci(sb)[0], "spearman_hi": ci(sb)[1],
                   "accuracy": ok.mean(), "acc_lo": ci(acc_b)[0], "acc_hi": ci(acc_b)[1],
                   "acc_always_no": (~truth).mean(), "no_lo": ci(no_b)[0], "no_hi": ci(no_b)[1],
                   "acc_always_yes": truth.mean(), "yes_lo": ci(yes_b)[0], "yes_hi": ci(yes_b)[1],
                   "acc_minus_always_no": ok.mean() - (~truth).mean(), "dno_lo": ci(acc_b - no_b)[0], "dno_hi": ci(acc_b - no_b)[1],
                   "n_says_yes": int(call.sum()), "n_truly_yes": int(truth.sum()),
                   "mean_actual_gain_when_yes": ga[call].mean() if call.any() else np.nan, "gain_yes_lo": ci(gy_b)[0], "gain_yes_hi": ci(gy_b)[1],
                   "mean_actual_gain_when_no": ga[~call].mean() if (~call).any() else np.nan,
                   "mean_pred_gain": gp.mean(), "pred_gain_min": gp.min(), "pred_gain_max": gp.max()})
    up = pd.DataFrame(up); up.to_csv(os.path.join(R, "upgrade_decision.csv"), index=False)

    # ---------------- task 4: saturation (full-data fit), by taxon; 50B/100B are extrapolation
    sat = []
    for k in KINDS:
        for scope in ["all"] + TAXA:
            sel = np.ones(n, bool) if scope == "all" else taxon == scope
            pt = (CS_full[k][sel, None] <= C_EXT[None, :]).mean(0)
            db = np.array([((CS[k][b][bi_] <= C_EXT[:, None]) & sel[bi_]).sum(1) / sel[bi_].sum() for b, bi_ in enumerate(boot_idx)])
            lo, hi = ci(db)
            for j, s in enumerate(LAB_EXT):
                sat.append({"model": k, "scope": scope, "n_assays": int(sel.sum()), "size": s, "n_params": C_EXT[j], "extrapolated": j >= 6,
                            "frac_past_peak": pt[j], "lo": lo[j], "hi": hi[j]})
    sat = pd.DataFrame(sat); sat.to_csv(os.path.join(R, "saturation.csv"), index=False)

    # ---------------- task 5: shallow-protein rule (held-out), Q1 and viral; cost in parameters
    choice = {"always 650M": np.full(n, 3), "always 15B": np.full(n, 5), "shallow rule (15B if Neff_L <= train-fold Q1 cutoff)": np.where(shallow15, 5, 3)}
    for k in KINDS: choice[f"model call {k} (15B if predicted gain > 0)"] = np.where(PR[k][:, 5] > PR[k][:, 3], 5, 3)
    sh = []
    for si, (scope, sel) in enumerate([("Q1 (lowest Neff/L)", Q == 0), ("Virus", taxon == "Virus"), ("all", np.ones(n, bool))]):
        idx = ALL[sel]; bs = idx[np.random.default_rng([0, 9 * 10 ** 6, si]).integers(0, len(idx), (B, len(idx)))]
        base = Y[bs, 3].mean(1)
        for name, pick in choice.items():
            v = Y[ALL, pick]; vb = v[bs].mean(1)
            sh.append({"scope": scope, "n_assays": len(idx), "rule": name, "mean_spearman": v[idx].mean(), "lo": ci(vb)[0], "hi": ci(vb)[1],
                       "diff_vs_650M": v[idx].mean() - Y[idx, 3].mean(), "diff_lo": ci(vb - base)[0], "diff_hi": ci(vb - base)[1],
                       "frac_assays_better_than_650M": (v[idx] > Y[idx, 3]).mean(), "n_pick_15B": int((pick[idx] == 5).sum()),
                       "mean_params": C[pick[idx]].mean(), "params_ratio_vs_650M": C[pick[idx]].mean() / 650e6})
    sh = pd.DataFrame(sh); sh.to_csv(os.path.join(R, "shallow_rule.csv"), index=False)

    # ---------------- the packaged predictor: grid table, band from full-data residuals, mean CI from param bootstrap
    Ng = np.array([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000.0])
    tab = []
    for k in KINDS:
        band = np.quantile(Y - v3.predict(k, TH[k]), [0.05, 0.95])
        m, blo, bhi = predict_spearman(Ng, C, k, TH[k], band)  # (11, 6)
        G = pred_grid(k, DR[k][v3.NAMES[k]].to_numpy(), np.log(Ng), lnC); glo, ghi = ci(G)
        for i, N_ in enumerate(Ng):
            for j in range(6):
                tab.append({"model": k, "MSA_Neff_L": N_, "size": v3.LAB[j], "pred_spearman": m[i, j], "mean_lo95": glo[i, j], "mean_hi95": ghi[i, j],
                            "band90_lo": blo[i, j], "band90_hi": bhi[i, j], "pred_gain_15B_vs_650M": m[i, 5] - m[i, 3], "say_run_15B": bool(m[i, 5] > m[i, 3])})
    tab = pd.DataFrame(tab); tab.to_csv(os.path.join(R, "predictor_table.csv"), index=False)

    # ---------------- figures
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for q in range(4):
        s = Q == q
        ax.scatter(PR[PRIMARY][s].ravel(), Y[s].ravel(), s=12, alpha=0.65, color=v3.QCOL[q], edgecolors="none", label=f"{v3.QLAB[q]} (n={s.sum()} assays)")
    lim = [min(Y.min(), PR[PRIMARY].min()) - 0.03, max(Y.max(), PR[PRIMARY].max()) + 0.03]
    ax.plot(lim, lim, "-", color="#52514e", lw=1.2, label="y = x"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    r_ = met.set_index("method").loc[PRIMARY]
    ax.text(0.03, 0.97, f"held-out MAE = {r_.MAE:.3f} [{r_.MAE_lo:.3f}, {r_.MAE_hi:.3f}]\n{n} assays x 6 sizes", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel(f"predicted Spearman, held-out ({MLAB[PRIMARY]})"); ax.set_ylabel("actual per-assay Spearman"); ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="lower right"); ax.set_title("Held-out predicted vs actual, all six ESM-2 sizes")
    fig.tight_layout(); fig.savefig(os.path.join(P, "predicted_vs_actual.png"), dpi=150); plt.close(fig)

    lg = np.linspace(np.log10(5e6), np.log10(1.2e11), 300); cg = 10 ** lg
    yf = (CS_full[PRIMARY][:, None] <= cg).mean(0)
    yb = np.array([(CS[PRIMARY][b][bi_][:, None] <= cg).mean(0) for b, bi_ in enumerate(boot_idx)]); ylo, yhi = ci(yb)
    x15 = np.log10(15e9); inr = lg <= x15
    fig, ax = plt.subplots(figsize=(8, 4.8)); col = "#1c5cab"
    ax.axvspan(x15, lg[-1], color="#52514e", alpha=0.10, lw=0, label="extrapolation beyond fitted range (>15B)")
    ax.fill_between(lg, ylo, yhi, color=col, alpha=0.18, lw=0, label="95% bootstrap CI")
    ax.plot(lg[inr], yf[inr], "-", color=col, lw=2, label=f"fraction of 216 assays with c* <= size ({MLAB[PRIMARY]})")
    ax.plot(lg[~inr | (np.arange(len(lg)) == inr.sum() - 1)], yf[~inr | (np.arange(len(lg)) == inr.sum() - 1)], "--", color=col, lw=2)
    sp = sat[(sat.model == PRIMARY) & (sat.scope == "all")]
    ax.plot(np.log10(sp.n_params[~sp.extrapolated]), sp.frac_past_peak[~sp.extrapolated], "o", color=col, ms=8, mec="#ffffff", mew=1.5)
    ax.plot(np.log10(sp.n_params[sp.extrapolated]), sp.frac_past_peak[sp.extrapolated], "o", mfc="#ffffff", color=col, ms=8, mew=2)
    ax.set_xticks(np.log10(C_EXT)); ax.set_xticklabels(LAB_EXT); ax.set_xlim(lg[0], lg[-1]); ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("ESM-2 size (parameters, log scale)"); ax.set_ylabel("assays already past predicted peak"); ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="upper left"); ax.set_title("Saturation: share of ProteinGym assays past the predicted peak size")
    fig.tight_layout(); fig.savefig(os.path.join(P, "saturation_curve.png"), dpi=150); plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for name, d in [("fit_params", params), ("fit_summary", fsum), ("cstar_per_quartile", cq), ("cv_fold_fits", pd.DataFrame(fold_rows)),
                    ("calibration_metrics", met), ("primary", pd.read_csv(os.path.join(R, "primary_choice.csv"))), ("breakdown", brk), ("upgrade", up.T),
                    ("saturation", sat[sat.scope == "all"]), ("saturation_taxon", sat[sat.scope != "all"].pivot_table(index=["model", "scope"], columns="size", values="frac_past_peak", sort=False)),
                    ("shallow_rule", sh), ("predictor_table (primary, 1/3/100/1000)", tab[(tab.model == PRIMARY) & tab.MSA_Neff_L.isin([1, 100, 1000])])]:
        print(f"\n== {name}"); print(d.round(4).to_string())
    print(f"done {time.time()-t0:.0f}s")

"""Brief v3: depth also lowers noise.  s(N) = s0 * N^-eta.  Tasks 1-6.

    k      = (c/c0) * N^gamma
    rho_P  = a / sqrt(a^2 + q k^(2 beta) + s0 N^-eta),  a = k/(1+k)
    rho_S  = (6/pi) arcsin(rho_P/2)
    k*(N)  : root of  beta*q*k^(2b)/(q*k^(2b)+s(N)) = 1/(1+k)   (brentq);  c* = c0 k*(N) N^-gamma

Copied and adapted from 04_theory_fit_v2.py (04 is untouched). Folds are read from v2's
results/theory_fit_v2/deployment_per_assay.csv so the split is identical to v2 task 9.
Usage: python -I 05_theory_fit_v3.py <proteingym_dir> [B=2000] [B_cv_refit=200] [workers]
Writes only into results/theory_fit_v3/ and plots/theory_fit_v3/.
"""
import sys, os, time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, brentq
from scipy.special import expit
from multiprocessing import Pool

np.seterr(all="ignore")  # overflow at extreme trial steps -> inf/0, handled by bounds

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
LAB = ["8M", "35M", "150M", "650M", "3B", "15B"]
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9]); lnC = np.log(C)
QLAB = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
QCOL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal blue ramp (validated in v1)
N_STARTS = 50

# ---------------- data (module level so pool workers have it)
t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
t = t[t.family == "ESM2"]
W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES]
meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "Neff_L_quartile"]]
dropped = list(meta.index[meta.MSA_Neff_L <= 0])
keep = meta.MSA_Neff_L > 0
W, meta = W[keep], meta[keep]
ids = W.index.to_numpy()
Y = W.to_numpy(); n = len(Y)
Nraw = meta.MSA_Neff_L.to_numpy(float); lnN = np.log(Nraw)
Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
assert Y.shape == (n, 6) and not np.isnan(Y).any() and (Q >= 0).all()
ALL = np.arange(n)
v2dep = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids]
FOLD = v2dep.fold.to_numpy(int)

# ---------------- model
NAMES = {"v3":   ["gamma", "eta", "ln_c0", "ln_q", "ln_s0", "beta"],
         "eta0": ["gamma", "ln_c0", "ln_q", "ln_s0", "beta"],
         "g0":   ["eta", "ln_c0", "ln_q", "ln_s0", "beta"],
         "sq":   ["gamma", "ln_c0", "ln_q", "beta", "ln_s_Q1", "ln_s_Q2", "ln_s_Q3", "ln_s_Q4"]}  # = v2 height-per-quartile
BND = {"gamma": (-5, 5), "eta": (-5, 5), "ln_c0": (-10, 60), "ln_q": (-60, 20), "beta": (0.01, 2)}  # ln_s*: (-20, 20)
START = {"gamma": (-1, 1), "eta": (-1, 1), "ln_c0": (10, 30), "ln_q": (-20, 3), "beta": (0.05, 2)}  # ln_s*: (-3, 3)
BTOL = {"gamma": 0.05, "eta": 0.05, "beta": 0.005}  # "at bound" tolerance; ln_* params: 0.5


def unpack(kind, th):
    """-> gamma, ln_c0, ln_q, beta, ls(lnN, q_idx) giving ln s per assay"""
    p = dict(zip(NAMES[kind], th))
    g = p.get("gamma", 0.0); eta = p.get("eta", 0.0)
    if kind == "sq":
        lsq = np.asarray(th[4:8]); ls = lambda lnN_, q_idx: lsq[q_idx]
    else:
        ls = lambda lnN_, q_idx: p["ln_s0"] - eta * lnN_
    return g, p["ln_c0"], p["ln_q"], p["beta"], ls


def rho_s_of_lnk(lnk, lnq, lns, beta):
    a = expit(lnk)  # = k/(1+k)
    rp = a / np.sqrt(a ** 2 + np.exp(lnq + 2 * beta * lnk) + np.exp(lns))
    return 6 / np.pi * np.arcsin(rp / 2)


def predict(kind, th, idx=ALL, lnC_=lnC):
    g, lc0, lq, b, ls = unpack(kind, th)
    lnk = lnC_[None, :] - lc0 + g * lnN[idx, None]
    return rho_s_of_lnk(lnk, lq, ls(lnN[idx], Q[idx])[:, None], b)


def ln_kstar(lnq, lns, beta):
    # increasing in u = ln k: -1 as u -> -inf, beta as u -> +inf, so exactly one root
    f = lambda u: beta * expit(2 * beta * u + lnq - lns) - expit(-u)
    return brentq(f, -200.0, 1e4, xtol=1e-10)


def ln_cstar(kind, th, lnN_, q_idx=0):
    g, lc0, lq, b, ls = unpack(kind, th)
    return lc0 + ln_kstar(lq, ls(lnN_, q_idx), b) - g * lnN_


def bounds(kind):
    lo, hi = zip(*[BND.get(p, (-20, 20)) for p in NAMES[kind]])
    return np.array(lo, float), np.array(hi, float)


def random_starts(kind, rng, m):
    lo, hi = zip(*[START.get(p, (-3, 3)) for p in NAMES[kind]])
    return rng.uniform(lo, hi, size=(m, len(lo)))


def fit(kind, idx, rng, extra=()):
    """N_STARTS random starts (+ optional extra); returns best x, rmse, status, (#random starts within 1%, 0.1% of best loss)."""
    lo, hi = bounds(kind)
    costs, best = [], None
    for j, x0 in enumerate(list(random_starts(kind, rng, N_STARTS)) + list(extra)):
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda th: (predict(kind, th, idx) - Y[idx]).ravel(), x0, method="trf", bounds=(lo, hi))
        if j < N_STARTS: costs.append(r.cost)
        if best is None or r.cost < best.cost: best = r
    costs = np.array(costs)
    n_within = (int((costs <= 1.01 * best.cost).sum()), int((costs <= 1.001 * best.cost).sum()))
    return best.x, np.sqrt(2 * best.cost / (len(idx) * 6)), best.status, n_within


CV_KINDS = ("v3", "eta0", "g0", "sq")


def boot_worker(args):
    b, idx, x_full = args
    x, rmse, st, nw = fit("v3", idx, np.random.default_rng([0, b]), extra=[x_full])
    return np.r_[b, x, rmse, st, nw[0], nw[1]]


def cvboot_worker(args):
    """Refit 5-fold CV inside one assay resample. Copies of an assay share a fold (no train/test leak)."""
    b, idx = args
    rng = np.random.default_rng([0, 3 * 10 ** 6, b])
    u = np.unique(idx); fold_of = np.full(n, -1)
    for f, part in enumerate(np.array_split(rng.permutation(u), 5)): fold_of[part] = f
    sse = np.zeros(len(CV_KINDS))
    for f in range(5):
        test, train = idx[fold_of[idx] == f], idx[fold_of[idx] != f]
        for i, k in enumerate(CV_KINDS):
            sse[i] += ((predict(k, fit(k, train, rng)[0], test) - Y[test]) ** 2).sum()
    return np.r_[b, np.sqrt(sse / (6 * len(idx)))]


def threshold_rule(idx):
    """v2 rule (copied): best single Neff_L threshold + (shallow size, deep size) pair on assays idx, by mean Spearman."""
    o = idx[np.argsort(Nraw[idx])]; Yo = Y[o]; m = len(o)
    cs = np.vstack([np.zeros(6), np.cumsum(Yo, 0)])
    tot = cs[-1]
    best = (-np.inf, None)
    for i in range(m + 1):
        if 0 < i < m and Nraw[o[i - 1]] == Nraw[o[i]]: continue
        val = (cs[i][:, None] + (tot - cs[i])[None, :]) / m
        a, bb = np.unravel_index(val.argmax(), val.shape)
        if val[a, bb] > best[0]:
            thr = -np.inf if i == 0 else (np.inf if i == m else np.sqrt(Nraw[o[i - 1]] * Nraw[o[i]]))
            best = (val[a, bb], (thr, a, bb))
    return best[1]


def ci(v): return np.percentile(v, 2.5), np.percentile(v, 97.5)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    B_CV = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (os.cpu_count() or 2) - 2)
    R = os.path.join(root, "results", "theory_fit_v3"); P = os.path.join(root, "plots", "theory_fit_v3")
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()

    # self-check: root-finder k* matches dense numeric argmax
    grid = np.linspace(-10, 15, 250001)
    for lq_, ls_, b_ in [(-3.0, 0.0, 1.0), (-8.0, 1.0, 0.3), (-1.0, -1.0, 1.7)]:
        assert abs(grid[np.argmax(rho_s_of_lnk(grid, lq_, ls_, b_))] - ln_kstar(lq_, ls_, b_)) < 1e-3

    # ---------------- task 1: full-data fit + bootstrap
    fits = {k: fit(k, ALL, np.random.default_rng([0, 10 ** 6, i])) for i, k in enumerate(NAMES)}
    print({k: (np.round(v[0], 3), round(v[1], 4), v[3]) for k, v in fits.items()}, f"{time.time()-t0:.0f}s", flush=True)
    boot_idx = rng.integers(0, n, size=(B, n))
    with Pool(WORKERS) as pool:
        res = pool.map(boot_worker, [(b, boot_idx[b], fits["v3"][0]) for b in range(B)], chunksize=4)
        print(f"boot done {time.time()-t0:.0f}s", flush=True)
        cvb = pool.map(cvboot_worker, [(b, boot_idx[b]) for b in range(B_CV)], chunksize=1) if B_CV else []
        print(f"cv-refit boot done {time.time()-t0:.0f}s", flush=True)
    D = pd.DataFrame(res, columns=["draw"] + NAMES["v3"] + ["rmse", "status", "n_starts_within_1pct", "n_starts_within_0.1pct"])
    D.to_csv(os.path.join(R, "bootstrap_draws_v3.csv"), index=False)

    def at_bound(v, p):
        lo, hi = BND.get(p, (-20, 20)); tol = BTOL.get(p, 0.5); return (v <= lo + tol) | (v >= hi - tol)
    ab = pd.DataFrame({p: at_bound(D[p].to_numpy(), p) for p in NAMES["v3"]})
    prow = []
    for kind in NAMES:
        th, rmse, st, nw = fits[kind]
        for j, p in enumerate(NAMES[kind] + ["rmse"]):
            rec = {"model": kind, "param": p, "estimate": th[j] if p != "rmse" else rmse, "lsq_status": st,
                   "full_fit_starts_within_1pct": nw[0], "full_fit_starts_within_0.1pct": nw[1]}
            if kind == "v3":
                v = D[p].to_numpy(); rec["lo"], rec["hi"] = ci(v)
                if p in ("gamma", "eta"): rec["boot_frac_le_0"] = (v <= 0).mean()
                if p == "beta": rec["boot_frac_ge_1"] = (v >= 1).mean()
                if p in ab: rec["boot_frac_at_bound"] = ab[p].mean()
            prow.append(rec)
    params = pd.DataFrame(prow); params.to_csv(os.path.join(R, "fit_params.csv"), index=False)
    v2sq = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "fit_params.csv")).query("model == 'sq' and param == 'rmse'").iloc[0]
    meta1 = pd.DataFrame([{"boot_frac_any_param_at_bound": ab.any(axis=1).mean(), "status_counts": str(D.status.value_counts().to_dict()),
                           "boot_median_within_1pct": D.n_starts_within_1pct.median(), "boot_median_within_0.1pct": D["n_starts_within_0.1pct"].median(),
                           "boot_frac_lt5_within_0.1pct": (D["n_starts_within_0.1pct"] < 5).mean(),
                           "rmse_v1_main": 0.1989, "rmse_v2_sq": v2sq.estimate, "rmse_v2_sq_lo": v2sq.lo, "rmse_v2_sq_hi": v2sq.hi}])
    meta1.to_csv(os.path.join(R, "fit_summary.csv"), index=False)

    # ---------------- task 2 + 4: c* per quartile and per 8 depth bins
    Xb = D[NAMES["v3"]].to_numpy()
    near_i = lambda l: int(np.abs(lnC - l).argmin())
    lo_in, hi_in = np.log(8e6), np.log(15e9)
    old = pd.read_csv(os.path.join(root, "results", "stratified_peaks_summary.csv"))
    old = old[(old.family == "ESM2") & (old.group == "MSA_Neff_L_quartile")].set_index("stratum")
    bin8 = pd.qcut(Nraw, 8, labels=False)
    rows = []
    for grp, labels, member in [("quartile", QLAB, Q), ("depth_bin_8", [f"B{i+1}" for i in range(8)], bin8)]:
        for gi, lab in enumerate(labels):
            sel = member == gi; Nm = np.median(Nraw[sel])
            lc = ln_cstar("v3", fits["v3"][0], np.log(Nm)); lcb = np.array([ln_cstar("v3", x, np.log(Nm)) for x in Xb])
            obs_curve = Y[sel].mean(0)
            ob = np.array([Y[sel][r].mean(0).argmax() for r in np.random.default_rng([0, 4 * 10 ** 6, gi, len(labels)]).integers(0, sel.sum(), (B, sel.sum()))])
            rec = {"group": grp, "stratum": lab, "n_assays": int(sel.sum()), "N_lo": Nraw[sel].min(), "N_hi": Nraw[sel].max(), "median_N": Nm,
                   "cstar": np.exp(lc), "cstar_lo": np.exp(ci(lcb)[0]), "cstar_hi": np.exp(ci(lcb)[1]),
                   "boot_frac_cstar_in_8M_15B": ((lcb >= lo_in) & (lcb <= hi_in)).mean(),
                   "pred_nearest": SIZES[near_i(lc)], "obs_best": SIZES[obs_curve.argmax()],
                   "obs_best_boot_range": f"{LAB[int(np.percentile(ob, 2.5))]}-{LAB[int(np.percentile(ob, 97.5))]}",
                   "boot_frac_pred_nearest_eq_obs_best": np.mean([near_i(l) == obs_curve.argmax() for l in lcb]),
                   "boot_frac_obs_best_eq_pred_nearest": (ob == near_i(lc)).mean()}
            if grp == "quartile": rec["obs_best_stratified_peaks_summary"] = old.loc[lab, "peak_model_mean"]
            rows.append(rec)
    peaks = pd.DataFrame(rows); peaks.to_csv(os.path.join(R, "peaks_pred_vs_obs.csv"), index=False)

    # ---------------- task 3 + 5: 5-fold CV (v2 folds), refit per training split
    cv_rows, dep_rows, thr_rows = [], [], []
    for f in range(5):
        test, train = ALL[FOLD == f], ALL[FOLD != f]
        th = {k: fit(k, train, np.random.default_rng([0, 2 * 10 ** 6, f, i]))[0] for i, k in enumerate(CV_KINDS)}
        pr = {k: predict(k, th[k], test) for k in th}
        lc = np.array([ln_cstar("v3", th["v3"], lnN[a]) for a in test]); pick_c = np.abs(lnC[None, :] - lc[:, None]).argmin(1)
        thr, sa, sb = threshold_rule(train); pick_d = np.where(Nraw[test] <= thr, sa, sb)
        thr_rows.append({"fold": f, "threshold_Neff_L": thr, "shallow_size": SIZES[sa], "deep_size": SIZES[sb], **{f"{p}_v3": v for p, v in zip(NAMES["v3"], th["v3"])}})
        for i, a in enumerate(test):
            dep_rows.append({"DMS_id": ids[a], "fold": f, "quartile": QLAB[Q[a]], "c_star_pred": np.exp(lc[i]),
                             "pick_a": 5, "pick_b": 3, "pick_c": pick_c[i], "pick_d": pick_d[i], "pick_e": int(Y[a].argmax())})
            for j in range(6):
                cv_rows.append({"DMS_id": ids[a], "fold": f, "model_size": SIZES[j], "obs": Y[a, j], **{f"pred_{k}": pr[k][i, j] for k in CV_KINDS}})
    cv = pd.DataFrame(cv_rows); cv.to_csv(os.path.join(R, "cv_heldout_predictions.csv"), index=False)
    pd.DataFrame(thr_rows).to_csv(os.path.join(R, "cv_fold_fits_and_threshold_rule.csv"), index=False)
    dep = pd.DataFrame(dep_rows).set_index("DMS_id").loc[ids]
    assert (dep.pick_d.to_numpy() == v2dep.pick_d.to_numpy()).all(), "threshold rule differs from v2"

    se = cv.assign(**{f"e_{k}": (cv[f"pred_{k}"] - cv.obs) ** 2 for k in CV_KINDS}).groupby("DMS_id")[[f"e_{k}" for k in CV_KINDS]].sum().loc[ids].to_numpy()
    rmse_of = lambda s: np.sqrt(s.sum(-2) / (6 * s.shape[-2]))
    pt = rmse_of(se); bt = rmse_of(se[boot_idx])
    CVB = np.array(cvb)[:, 1:] if B_CV else None
    if B_CV: pd.DataFrame(np.array(cvb), columns=["draw"] + [f"rmse_{k}" for k in CV_KINDS]).to_csv(os.path.join(R, "cv_refit_bootstrap_draws.csv"), index=False)
    cvs = []
    for i, k in enumerate(CV_KINDS):
        rec = {"model": k, "heldout_rmse": pt[i], "lo": ci(bt[:, i])[0], "hi": ci(bt[:, i])[1]}
        if B_CV: rec["refit_lo"], rec["refit_hi"] = ci(CVB[:, i])
        cvs.append(rec)
    for i in (1, 2, 3):
        d = bt[:, 0] - bt[:, i]
        rec = {"model": f"v3 - {CV_KINDS[i]}", "heldout_rmse": pt[0] - pt[i], "lo": ci(d)[0], "hi": ci(d)[1], "frac_assays_v3_better": (se[:, 0] < se[:, i]).mean()}
        if B_CV: rec["refit_lo"], rec["refit_hi"] = ci(CVB[:, 0] - CVB[:, i]); rec["refit_frac_v3_better"] = (CVB[:, 0] < CVB[:, i]).mean()
        cvs.append(rec)
    cvs = pd.DataFrame(cvs); cvs.to_csv(os.path.join(R, "cv_summary.csv"), index=False)

    rules = {"a": "always 15B", "b": "always 650M", "c": "v3 model c*", "d": "v2 depth threshold", "e": "oracle"}
    V = np.stack([Y[ALL, dep[f"pick_{r}"].to_numpy()] for r in rules], 1)
    drows = []
    for scope, sel in [("all", ALL), ("Q1 only", ALL[Q == 0])]:
        bi = np.random.default_rng([0, 5 * 10 ** 6, len(sel)]).integers(0, len(sel), (B, len(sel)))
        Vs = V[sel]; Vb = Vs[bi].mean(1)
        for i, (r, name) in enumerate(rules.items()):
            picks = dep[f"pick_{r}"].to_numpy()[sel]; d = Vb[:, i] - Vb[:, 1]
            drows.append({"scope": scope, "n_assays": len(sel), "rule": f"({r}) {name}", "mean_heldout_spearman": Vs[:, i].mean(), "lo": ci(Vb[:, i])[0], "hi": ci(Vb[:, i])[1],
                          "diff_vs_650M": Vs[:, i].mean() - Vs[:, 1].mean(), "diff_lo": ci(d)[0], "diff_hi": ci(d)[1],
                          "mean_params": C[picks].mean(), **{f"n_{LAB[j]}": int((picks == j).sum()) for j in range(6)}})
    dsum = pd.DataFrame(drows); dsum.to_csv(os.path.join(R, "deployment_rules.csv"), index=False)
    dep.assign(**{f"spearman_{r}": V[:, i] for i, r in enumerate(rules)}).to_csv(os.path.join(R, "deployment_per_assay.csv"))

    # ---------------- task 6: one figure
    qrng = np.random.default_rng([0, 6 * 10 ** 6])
    lgrid = np.linspace(lnC[0], lnC[-1], 200)
    Pv = predict("v3", fits["v3"][0]); Pg = predict("v3", fits["v3"][0], ALL, lgrid)
    qc, fig = [], plt.figure(figsize=(9, 5.2)); ax = fig.gca()
    for q in range(4):
        sel = Q == q; m = Y[sel].mean(0)
        bm = Y[sel][qrng.integers(0, sel.sum(), (B, sel.sum()))].mean(1)
        lo, hi = np.percentile(bm, 2.5, 0), np.percentile(bm, 97.5, 0)
        row = peaks[(peaks.group == "quartile") & (peaks.stratum == QLAB[q])].iloc[0]
        for j in range(6):
            qc.append({"quartile": QLAB[q], "model_size": SIZES[j], "obs_mean": m[j], "obs_lo": lo[j], "obs_hi": hi[j], "pred_v3": Pv[sel, j].mean()})
        off = (q - 1.5) * 0.02
        ax.errorbar(np.log10(C) + off, m, yerr=[m - lo, hi - m], fmt="o", color=QCOL[q], ms=8, capsize=3, label=f"{QLAB[q]} observed (n={sel.sum()})")
        curve = Pg[sel].mean(0)
        ax.plot(lgrid / np.log(10), curve, "-", color=QCOL[q], lw=2)
        if lnC[0] <= np.log(row.cstar) <= lnC[-1]:
            ax.plot(np.log10(row.cstar), np.interp(np.log(row.cstar), lgrid, curve), "v", color=QCOL[q], ms=11, mec="#ffffff", mew=1.5)
    ax.plot([], [], "-", color="#52514e", lw=2, label="v3 predicted (quartile mean)")
    ax.plot([], [], "v", color="#52514e", ms=10, label="predicted c* at quartile median N")
    ax.set_xticks(np.log10(C)); ax.set_xticklabels(LAB); ax.set_xlabel("ESM-2 size"); ax.set_ylabel("mean Spearman across assays")
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("ESM-2: observed quartile means (95% bootstrap CI) vs v3 model")
    fig.tight_layout(); fig.savefig(os.path.join(P, "quartile_curves_obs_vs_v3.png"), dpi=150); plt.close(fig)
    qc = pd.DataFrame(qc); qc.to_csv(os.path.join(R, "quartile_curves_obs_vs_pred.csv"), index=False)
    fq = {"n_outside_obs_CI_of_24": int(((qc.pred_v3 < qc.obs_lo) | (qc.pred_v3 > qc.obs_hi)).sum()),
          "rmse_vs_quartile_means": np.sqrt(((qc.pred_v3 - qc.obs_mean) ** 2).mean())}
    pd.DataFrame([fq]).to_csv(os.path.join(R, "fit_quality_summary.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("dropped (MSA_Neff_L<=0):", dropped, " n_assays:", n)
    print(params.round(4).to_string(index=False)); print(meta1.T.to_string())
    print(ab.mean().round(4).to_string())
    print(peaks.round(4).to_string(index=False))
    print(cvs.round(5).to_string(index=False))
    print(pd.DataFrame(thr_rows).round(3).to_string(index=False))
    print(dsum.round(4).to_string(index=False))
    print(qc.round(3).to_string(index=False)); print(fq)
    print(f"done {time.time()-t0:.0f}s")

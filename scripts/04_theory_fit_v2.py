"""Brief v2: toy capacity model with slower memorization growth (q*k^(2*beta)), tasks 1-9.

    k      = (c/c0) * N^gamma [* L^delta]
    rho_P  = a / sqrt(a^2 + q k^(2 beta) + s),  a = k/(1+k)
    rho_S  = (6/pi) arcsin(rho_P/2)
    k*     : root of  beta*q*k^(2b)/(q*k^(2b)+s) = 1/(1+k)   (brentq);  c* = c0 k* N^-gamma

Copied and adapted from 03_theory_fit.py (03 is untouched).
Usage: python -I 04_theory_fit_v2.py <proteingym_dir> [B=2000] [workers]
Writes only into results/theory_fit_v2/ and plots/theory_fit_v2/.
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
meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "seq_len", "Neff_L_quartile"]]
dropped = list(meta.index[meta.MSA_Neff_L <= 0])
keep = meta.MSA_Neff_L > 0
W, meta = W[keep], meta[keep]
ids = W.index.to_numpy()
Y = W.to_numpy(); n = len(Y)
Nraw = meta.MSA_Neff_L.to_numpy(float); lnN = np.log(Nraw); lnL = np.log(meta.seq_len.to_numpy(float))
Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
assert Y.shape == (n, 6) and not np.isnan(Y).any() and (Q >= 0).all()
ALL = np.arange(n)

# ---------------- model
NAMES = {"main": ["gamma", "ln_c0", "ln_q", "ln_s", "beta"],
         "g0":   ["ln_c0", "ln_q", "ln_s", "beta"],
         "b1":   ["gamma", "ln_c0", "ln_q", "ln_s"],
         "sq":   ["gamma", "ln_c0", "ln_q", "beta", "ln_s_Q1", "ln_s_Q2", "ln_s_Q3", "ln_s_Q4"],
         "len":  ["gamma", "delta", "ln_c0", "ln_q", "ln_s", "beta"]}
BND = {"gamma": (-5, 5), "delta": (-5, 5), "ln_c0": (-10, 60), "ln_q": (-60, 20), "beta": (0.01, 2)}  # ln_s*: (-20, 20)
START = {"gamma": (-1, 1), "delta": (-1, 1), "ln_c0": (10, 30), "ln_q": (-20, 3), "beta": (0.05, 2)}  # ln_s*: (-3, 3)


def unpack(kind, th):
    """-> gamma, delta, ln_c0, ln_q, ln_s (scalar or per-quartile array), beta"""
    if kind == "main": return th[0], 0.0, th[1], th[2], th[3], th[4]
    if kind == "g0":   return 0.0, 0.0, th[0], th[1], th[2], th[3]
    if kind == "b1":   return th[0], 0.0, th[1], th[2], th[3], 1.0
    if kind == "sq":   return th[0], 0.0, th[1], th[2], np.asarray(th[4:8]), th[3]
    if kind == "len":  return th[0], th[1], th[2], th[3], th[4], th[5]


def rho_s_of_lnk(lnk, lnq, lns, beta):
    a = expit(lnk)  # = k/(1+k)
    rp = a / np.sqrt(a ** 2 + np.exp(lnq + 2 * beta * lnk) + np.exp(lns))
    return 6 / np.pi * np.arcsin(rp / 2)


def predict(kind, th, idx=ALL):
    g, d, lc0, lq, ls, b = unpack(kind, th)
    lnk = lnC[None, :] - lc0 + g * lnN[idx, None] + d * lnL[idx, None]
    ls = ls[Q[idx]][:, None] if np.ndim(ls) else ls
    return rho_s_of_lnk(lnk, lq, ls, b)


def ln_kstar(lnq, lns, beta):
    # increasing in u = ln k: -1 as u -> -inf, beta as u -> +inf, so exactly one root
    f = lambda u: beta * expit(2 * beta * u + lnq - lns) - expit(-u)
    return brentq(f, -200.0, 1e4, xtol=1e-10)


def ln_cstar(kind, th, lnN_, q_idx=None, lnL_=0.0):
    g, d, lc0, lq, ls, b = unpack(kind, th)
    ls = ls[q_idx] if np.ndim(ls) else ls
    return lc0 + ln_kstar(lq, ls, b) - g * lnN_ - d * lnL_


def bounds(kind):
    lo, hi = zip(*[BND.get(p, (-20, 20)) for p in NAMES[kind]])
    return np.array(lo, float), np.array(hi, float)


def random_starts(kind, rng, m):
    lo, hi = zip(*[START.get(p, (-3, 3)) for p in NAMES[kind]])
    return rng.uniform(lo, hi, size=(m, len(lo)))


def fit(kind, idx, rng, extra=()):
    """N_STARTS random starts (+ optional extra starts); returns best x, rmse, status, #random starts within 1% of best loss."""
    lo, hi = bounds(kind)
    costs, best = [], None
    for j, x0 in enumerate(list(random_starts(kind, rng, N_STARTS)) + list(extra)):
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda th: (predict(kind, th, idx) - Y[idx]).ravel(), x0, method="trf", bounds=(lo, hi))
        if j < N_STARTS: costs.append(r.cost)
        if best is None or r.cost < best.cost: best = r
    costs = np.array(costs)
    n_within = (int((costs <= 1.01 * best.cost).sum()), int((costs <= 1.001 * best.cost).sum()))  # 1% (brief) and 0.1%
    return best.x, np.sqrt(2 * best.cost / (len(idx) * 6)), best.status, n_within


def boot_worker(args):
    b, idx, full_x = args
    rng = np.random.default_rng([0, b])
    out = {}
    for kind in ("main", "sq", "len"):
        x, rmse, st, nw = fit(kind, idx, rng, extra=[full_x[kind]])
        out[kind] = np.r_[b, x, rmse, st, nw[0], nw[1]]
    return out


def threshold_rule(idx):
    """Best single Neff_L threshold + (shallow size, deep size) pair on assays idx, by mean Spearman."""
    o = idx[np.argsort(Nraw[idx])]; Yo = Y[o]; m = len(o)
    cs = np.vstack([np.zeros(6), np.cumsum(Yo, 0)])        # cs[i] = sum over the i shallowest
    tot = cs[-1]
    best = (-np.inf, None)
    for i in range(m + 1):                                   # first i assays are shallow
        if 0 < i < m and Nraw[o[i - 1]] == Nraw[o[i]]: continue  # cannot split tied N
        val = (cs[i][:, None] + (tot - cs[i])[None, :]) / m   # [shallow size, deep size]
        a, bb = np.unravel_index(val.argmax(), val.shape)
        if val[a, bb] > best[0]:
            thr = -np.inf if i == 0 else (np.inf if i == m else np.sqrt(Nraw[o[i - 1]] * Nraw[o[i]]))
            best = (val[a, bb], (thr, a, bb))
    return best[1]


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 2)
    R = os.path.join(root, "results", "theory_fit_v2"); P = os.path.join(root, "plots", "theory_fit_v2")
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()

    # self-checks: root-finder k* matches numeric argmax; beta=1 reproduces closed form (s/q)^(1/3)
    grid = np.linspace(-10, 15, 250001)
    for lq_, ls_, b_ in [(-3.0, 0.0, 1.0), (-8.0, 1.0, 0.3), (-1.0, -1.0, 1.7)]:
        assert abs(grid[np.argmax(rho_s_of_lnk(grid, lq_, ls_, b_))] - ln_kstar(lq_, ls_, b_)) < 1e-3
    assert abs(ln_kstar(-3.0, 0.0, 1.0) - 1.0) < 1e-8

    # ---------------- full-data fits
    fits = {k: fit(k, ALL, np.random.default_rng([0, 10 ** 6, i])) for i, k in enumerate(NAMES)}
    print({k: (np.round(v[0], 3), round(v[1], 4), v[3]) for k, v in fits.items()}, f"{time.time()-t0:.0f}s", flush=True)
    full_x = {k: fits[k][0] for k in ("main", "sq", "len")}

    # ---------------- bootstrap (same assay resamples for every variant)
    boot_idx = rng.integers(0, n, size=(B, n))
    res = {k: [] for k in ("main", "sq", "len")}
    with Pool(WORKERS) as pool:
        for j, out in enumerate(pool.imap(boot_worker, [(b, boot_idx[b], full_x) for b in range(B)], chunksize=4)):
            for k in res: res[k].append(out[k])
            if j % 100 == 0: print(f"boot {j}/{B}  {time.time()-t0:.0f}s", flush=True)
    draws = {}
    for k in res:
        draws[k] = pd.DataFrame(res[k], columns=["draw"] + NAMES[k] + ["rmse", "status", "n_starts_within_1pct", "n_starts_within_0.1pct"])
        draws[k].to_csv(os.path.join(R, f"bootstrap_draws_{k}.csv"), index=False)

    def pinned(v, p, tol=0.5):
        lo, hi = BND.get(p, (-20, 20)); tol = tol if p == "ln_q" else 0.005  # within 0.5 in ln q, 0.005 in beta
        return (v <= lo + tol) | (v >= hi - tol)

    prow = []
    for kind in NAMES:
        th, rmse, st, nw = fits[kind]
        for j, p in enumerate(NAMES[kind] + ["rmse"]):
            rec = {"model": kind, "param": p, "estimate": th[j] if p != "rmse" else rmse, "lsq_status": st, "full_fit_starts_within_1pct": nw[0], "full_fit_starts_within_0.1pct": nw[1]}
            if kind in draws:
                v = draws[kind][p].to_numpy()
                rec.update(lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), boot_median=np.median(v))
                if p in ("gamma", "delta"): rec["boot_frac_le_0"] = (v <= 0).mean()
                if p == "beta": rec["boot_frac_ge_1"] = (v >= 1).mean()
                if p in ("ln_q", "beta"): rec["boot_frac_at_bound"] = pinned(v, p).mean()
            prow.append(rec)
    params = pd.DataFrame(prow); params.to_csv(os.path.join(R, "fit_params.csv"), index=False)
    starts_summary = pd.DataFrame([{"model": k, "tol": tol, "full_fit": fits[k][3][i],
                                    "boot_median": draws[k][f"n_starts_within_{tol}"].median(),
                                    "boot_min": draws[k][f"n_starts_within_{tol}"].min(),
                                    "boot_frac_lt_5": (draws[k][f"n_starts_within_{tol}"] < 5).mean()}
                                   for k in draws for i, tol in enumerate(["1pct", "0.1pct"])])
    starts_summary.to_csv(os.path.join(R, "multistart_summary.csv"), index=False)

    # ---------------- task 2/6: c* per quartile, in-range fraction
    Nmed = np.array([np.median(Nraw[Q == q]) for q in range(4)])
    old = pd.read_csv(os.path.join(root, "results", "stratified_peaks_summary.csv"))
    old = old[(old.family == "ESM2") & (old.group == "MSA_Neff_L_quartile")].set_index("stratum")
    near = lambda l: SIZES[np.abs(lnC - l).argmin()]
    lo_in, hi_in = np.log(8e6), np.log(15e9)
    pk = []
    for q in range(4):
        rec = {"quartile": QLAB[q], "n_assays": int((Q == q).sum()), "median_Neff_L": Nmed[q],
               "obs_peak (stratified_peaks_summary)": old.loc[QLAB[q], "peak_model_mean"],
               "obs_peak_boot_index_2.5-97.5": f"{old.loc[QLAB[q], 'boot_peak_index_2.5pct']}-{old.loc[QLAB[q], 'boot_peak_index_97.5pct']}"}
        for kind in ("main", "sq"):
            lc = ln_cstar(kind, fits[kind][0], np.log(Nmed[q]), q)
            lcb = np.array([ln_cstar(kind, r, np.log(Nmed[q]), q) for r in draws[kind][NAMES[kind]].to_numpy()])
            rec.update({f"cstar_{kind}": np.exp(lc), f"cstar_{kind}_lo": np.exp(np.percentile(lcb, 2.5)), f"cstar_{kind}_hi": np.exp(np.percentile(lcb, 97.5)),
                        f"nearest_{kind}": near(lc), f"boot_frac_cstar_in_8M_15B_{kind}": ((lcb >= lo_in) & (lcb <= hi_in)).mean(),
                        f"boot_frac_nearest_eq_obs_{kind}": np.mean([near(l) == old.loc[QLAB[q], "peak_model_mean"] for l in lcb])})
        pk.append(rec)
    peaks = pd.DataFrame(pk); peaks.to_csv(os.path.join(R, "peaks_pred_vs_obs.csv"), index=False)

    # ---------------- task 3 + 9: 5-fold CV over assays
    folds = np.array_split(rng.permutation(n), 5)
    cv_rows, dep_rows, thr_rows = [], [], []
    for f, test in enumerate(folds):
        train = np.setdiff1d(ALL, test)
        th = {k: fit(k, train, np.random.default_rng([0, 2 * 10 ** 6, f, i]))[0] for i, k in enumerate(("main", "g0", "b1"))}
        pr = {k: predict(k, th[k], test) for k in th}
        lc = np.array([ln_cstar("main", th["main"], lnN[a]) for a in test]); pick_c = np.abs(lnC[None, :] - lc[:, None]).argmin(1)
        thr, sa, sb = threshold_rule(train)
        pick_d = np.where(Nraw[test] <= thr, sa, sb)
        thr_rows.append({"fold": f, "threshold_Neff_L": thr, "shallow_size": SIZES[sa], "deep_size": SIZES[sb],
                         "gamma_fold": th["main"][0], "beta_fold": th["main"][4]})
        for i, a in enumerate(test):
            dep_rows.append({"DMS_id": ids[a], "fold": f, "c_star_pred": np.exp(lc[i]),
                             "pick_a": 5, "pick_b": 3, "pick_c": pick_c[i], "pick_d": pick_d[i], "pick_e": int(Y[a].argmax())})
            for j in range(6):
                cv_rows.append({"DMS_id": ids[a], "fold": f, "model_size": SIZES[j], "obs": Y[a, j],
                                "pred_free": pr["main"][i, j], "pred_gamma0": pr["g0"][i, j], "pred_beta1": pr["b1"][i, j]})
    cv = pd.DataFrame(cv_rows); cv.to_csv(os.path.join(R, "cv_heldout_predictions.csv"), index=False)
    pd.DataFrame(thr_rows).to_csv(os.path.join(R, "deployment_threshold_rule_per_fold.csv"), index=False)
    dep = pd.DataFrame(dep_rows).set_index("DMS_id").loc[ids]

    se = cv.assign(**{f"e_{m}": (cv[f"pred_{m}"] - cv.obs) ** 2 for m in ("free", "gamma0", "beta1")}) \
        .groupby("DMS_id")[["e_free", "e_gamma0", "e_beta1"]].sum().loc[ids].to_numpy()
    rmse_of = lambda s: np.sqrt(s.sum(-2) / (6 * s.shape[-2]))
    pt = rmse_of(se); bt = rmse_of(se[boot_idx])  # (3,), (B,3)
    cvs = [{"model": m, "heldout_rmse": pt[i], "lo": np.percentile(bt[:, i], 2.5), "hi": np.percentile(bt[:, i], 97.5)}
           for i, m in enumerate(["free gamma, free beta", "gamma = 0", "beta = 1"])]
    for i, m in [(1, "free - (gamma=0)"), (2, "free - (beta=1)")]:
        d = bt[:, 0] - bt[:, i]
        cvs.append({"model": m, "heldout_rmse": pt[0] - pt[i], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                    "frac_assays_free_better": (se[:, 0] < se[:, i]).mean()})
    cvs = pd.DataFrame(cvs); cvs.to_csv(os.path.join(R, "cv_summary.csv"), index=False)

    # task 9 summary
    rules = {"a": "always 15B", "b": "always 650M", "c": "v2 model c*", "d": "depth threshold", "e": "oracle"}
    V = np.stack([Y[ALL, dep[f"pick_{r}"].to_numpy()] for r in rules], 1); Vb = V[boot_idx].mean(1)
    drows = []
    for i, (r, name) in enumerate(rules.items()):
        picks = dep[f"pick_{r}"].to_numpy(); diff = Vb[:, i] - Vb[:, 1]
        drows.append({"rule": f"({r}) {name}", "mean_heldout_spearman": V[:, i].mean(), "lo": np.percentile(Vb[:, i], 2.5), "hi": np.percentile(Vb[:, i], 97.5),
                      "diff_vs_650M": V[:, i].mean() - V[:, 1].mean(), "diff_lo": np.percentile(diff, 2.5), "diff_hi": np.percentile(diff, 97.5),
                      "mean_params": C[picks].mean(), **{f"n_{LAB[j]}": int((picks == j).sum()) for j in range(6)}})
    dsum = pd.DataFrame(drows); dsum.to_csv(os.path.join(R, "deployment_rules.csv"), index=False)
    dep.assign(**{f"spearman_{r}": V[:, i] for i, r in enumerate(rules)}).to_csv(os.path.join(R, "deployment_per_assay.csv"))

    # ---------------- quartile curves (tasks 7, 8)
    def qmeans(idx): return np.array([Y[idx][Q[idx] == q].mean(0) for q in range(4)])
    Mobs = qmeans(ALL); Mb = np.stack([qmeans(boot_idx[b]) for b in range(B)])
    lg = np.log10(C)
    gam = fits["main"][0][0]

    def xpeak_var(M, gamma):
        xp = lg[M.argmax(1)] + gamma * np.log10(Nmed); return np.var(xp, ddof=1), xp
    v0, xp0 = xpeak_var(Mobs, 0.0); v1, xp1 = xpeak_var(Mobs, gam)
    vb0 = np.array([xpeak_var(Mb[b], 0.0)[0] for b in range(B)])
    vb1 = np.array([xpeak_var(Mb[b], draws["main"].gamma[b])[0] for b in range(B)])
    col = pd.DataFrame([{"gamma_used": "0", "var_x_peak": v0, "lo": np.percentile(vb0, 2.5), "hi": np.percentile(vb0, 97.5), "x_peaks": "; ".join(f"{x:.3f}" for x in xp0)},
                        {"gamma_used": f"{gam:.4f}", "var_x_peak": v1, "lo": np.percentile(vb1, 2.5), "hi": np.percentile(vb1, 97.5), "x_peaks": "; ".join(f"{x:.3f}" for x in xp1)},
                        {"gamma_used": "diff (fitted - 0)", "var_x_peak": v1 - v0, "lo": np.percentile(vb1 - vb0, 2.5), "hi": np.percentile(vb1 - vb0, 97.5),
                         "x_peaks": f"boot frac fitted<gamma0: {(vb1 < vb0).mean():.3f}"}])
    col.to_csv(os.path.join(R, "collapse_peak_x_variance.csv"), index=False)

    _, _, lc0_, lq_, ls_, b_ = unpack("main", fits["main"][0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, gg, ttl in [(axes[0], 0.0, "gamma = 0"), (axes[1], gam, f"fitted gamma = {gam:.3f} (v2)")]:
        for q in range(4):
            ax.plot(lg + gg * np.log10(Nmed[q]), Mobs[q] / Mobs[q].max(), "-o", color=QCOL[q], lw=2, ms=8, label=f"{QLAB[q]}, median N={Nmed[q]:.3g}")
        ax.set_title(ttl); ax.set_xlabel("x = log10(c) + gamma*log10(N_median)"); ax.grid(alpha=.25)
    xs = np.linspace(*axes[1].get_xlim(), 400)
    mc = rho_s_of_lnk(xs * np.log(10) - lc0_, lq_, ls_, b_)
    axes[1].plot(xs, mc / mc.max(), color="#52514e", lw=2, ls="--", label=f"v2 model, beta={b_:.2f} (normalized)")
    xk = (lc0_ + ln_kstar(lq_, ls_, b_)) / np.log(10)  # model peak x; drawn only if inside the data range
    if xs[0] <= xk <= xs[-1]: axes[1].axvline(xk, color="#52514e", lw=1, ls=":", label="model peak k*")
    axes[0].set_ylabel("quartile mean Spearman / quartile max")
    for ax in axes: ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Collapse test (v2). Var of peak x across quartiles: {v0:.3f} (gamma=0) vs {v1:.3f} (fitted)")
    fig.tight_layout(); fig.savefig(os.path.join(P, "collapse_gamma0_vs_fitted_v2.png"), dpi=150); plt.close(fig)

    Pm, Ps = predict("main", fits["main"][0]), predict("sq", fits["sq"][0])
    qc = pd.DataFrame([{"quartile": QLAB[q], "model_size": SIZES[j], "obs_mean": Mobs[q, j], "obs_lo": np.percentile(Mb[:, q, j], 2.5),
                        "obs_hi": np.percentile(Mb[:, q, j], 97.5), "pred_main": Pm[Q == q, j].mean(), "pred_sq": Ps[Q == q, j].mean()}
                       for q in range(4) for j in range(6)])
    qc.to_csv(os.path.join(R, "quartile_curves_obs_vs_pred.csv"), index=False)
    fq = pd.DataFrame([{"model": m, "n_outside_obs_CI_of_24": int(((qc[m] < qc.obs_lo) | (qc[m] > qc.obs_hi)).sum()),
                        "rmse_vs_quartile_means": np.sqrt(((qc[m] - qc.obs_mean) ** 2).mean())} for m in ("pred_main", "pred_sq")])
    fq.to_csv(os.path.join(R, "fit_quality_summary.csv"), index=False)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for q, ax in enumerate(axes):
        d = qc[qc.quartile == QLAB[q]]
        ax.errorbar(range(6), d.obs_mean, yerr=[np.clip(d.obs_mean - d.obs_lo, 0, None), np.clip(d.obs_hi - d.obs_mean, 0, None)],
                    fmt="o", color=QCOL[q], ms=8, capsize=3, label="observed mean, 95% CI")
        ax.plot(range(6), d.pred_main, "-", color="#52514e", lw=2, label="v2 model: shared s")
        ax.plot(range(6), d.pred_sq, "--", color="#52514e", lw=2, label="v2 model: s per quartile")
        ax.set_xticks(range(6)); ax.set_xticklabels(LAB); ax.set_title(f"{QLAB[q]} (n={int((Q == q).sum())})", fontsize=10); ax.grid(alpha=.25)
    axes[0].set_ylabel("mean Spearman across assays"); axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("ESM-2 v2: observed vs fitted quartile-mean curves (bootstrap 95% CI over assays)")
    fig.tight_layout(); fig.savefig(os.path.join(P, "fit_quality_quartile_curves_v2.png"), dpi=150); plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("dropped (MSA_Neff_L<=0):", dropped, " n_assays:", n)
    print(params.round(4).to_string(index=False))
    print(starts_summary.to_string(index=False))
    for k in draws: print(k, "status counts:", draws[k].status.value_counts().to_dict())
    print(peaks.round(4).T.to_string())
    print(cvs.round(4).to_string(index=False))
    print(pd.DataFrame(thr_rows).round(4).to_string(index=False))
    print(dsum.round(4).to_string(index=False))
    print(col.to_string(index=False))
    print(qc.round(3).to_string(index=False))
    print(fq.round(4).to_string(index=False))
    print(f"done {time.time()-t0:.0f}s")

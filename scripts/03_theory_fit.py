"""Fit the toy capacity model to per-assay ESM-2 zero-shot Spearman (IMLO theory-fit brief, tasks 1-8).

    k      = (c/c0) * N^gamma [* L^delta]
    rho_P  = a / sqrt(a^2 + q k^2 + s),  a = k/(1+k)
    rho_S  = (6/pi) arcsin(rho_P/2)
    k*     = (s/q)^(1/3),  c* = c0 k* N^-gamma

Usage: python -I 03_theory_fit.py <proteingym_dir> [B=2000]
Writes only into results/theory_fit/ and plots/theory_fit/.
"""
import sys, os, time
import numpy as np
np.seterr(all="ignore")  # overflow at extreme trial steps -> inf/0, handled by bounds
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
R = os.path.join(root, "results", "theory_fit"); P = os.path.join(root, "plots", "theory_fit")
os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
rng = np.random.default_rng(0)
t0 = time.time()

SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
LAB = ["8M", "35M", "150M", "650M", "3B", "15B"]
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9]); lnC = np.log(C)
QLAB = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
QCOL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal blue ramp, validated (dataviz validator, light)

# ---------------- data
t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
t = t[t.family == "ESM2"]
W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES]
meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "seq_len", "Neff_L_quartile"]]
dropped = list(meta.index[meta.MSA_Neff_L <= 0])
keep = meta.MSA_Neff_L > 0
W, meta = W[keep], meta[keep]
ids = W.index.to_numpy()
Y = W.to_numpy(); n = len(Y)
lnN = np.log(meta.MSA_Neff_L.to_numpy(float)); lnL = np.log(meta.seq_len.to_numpy(float))
Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
assert Y.shape == (n, 6) and not np.isnan(Y).any() and (Q >= 0).all()

# ---------------- model
NAMES = {"main": ["gamma", "ln_c0", "ln_q", "ln_s"],
         "null": ["ln_c0", "ln_q", "ln_s"],
         "sq":   ["gamma", "ln_c0", "ln_q", "ln_s_Q1", "ln_s_Q2", "ln_s_Q3", "ln_s_Q4"],
         "len":  ["gamma", "delta", "ln_c0", "ln_q", "ln_s"]}


def unpack(kind, th):
    if kind == "main": return th[0], 0.0, th[1], th[2], th[3]
    if kind == "null": return 0.0, 0.0, th[0], th[1], th[2]
    if kind == "sq":   return th[0], 0.0, th[1], th[2], np.asarray(th[3:7])
    if kind == "len":  return th[0], th[1], th[2], th[3], th[4]


def rho_s_of_lnk(lnk, lnq, lns):
    a = 1 / (1 + np.exp(-lnk))  # = k/(1+k), stable for large k
    rp = a / np.sqrt(a ** 2 + np.exp(lnq + 2 * lnk) + np.exp(lns))
    return 6 / np.pi * np.arcsin(rp / 2)


def predict(kind, th, idx=slice(None)):
    g, d, lc0, lq, ls = unpack(kind, th)
    lnk = lnC[None, :] - lc0 + g * lnN[idx, None] + d * lnL[idx, None]
    ls = ls[Q[idx]][:, None] if np.ndim(ls) else ls
    return rho_s_of_lnk(lnk, lq, ls)


def ln_cstar(kind, th, lnN_, q_idx=None, lnL_=None):
    g, d, lc0, lq, ls = unpack(kind, th)
    ls = ls[q_idx] if np.ndim(ls) else ls
    return lc0 + (ls - lq) / 3 - g * lnN_ - (d * lnL_ if d else 0.0)


BND = {"gamma": (-5, 5), "delta": (-5, 5), "ln_c0": (-10, 60), "ln_q": (-60, 20)}  # ln_s*: (-20, 20)


def bounds(kind):
    lo, hi = zip(*[BND.get(p, (-20, 20)) for p in NAMES[kind]])
    return np.array(lo, float), np.array(hi, float)


def fit(kind, idx, starts):
    best = None
    lo, hi = bounds(kind)
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda th: (predict(kind, th, idx) - Y[idx]).ravel(), x0, method="trf", bounds=(lo, hi))
        if best is None or r.cost < best.cost: best = r
    rmse = np.sqrt(2 * best.cost / (len(idx) * 6))
    return best.x, rmse, best.status


def main_starts():
    return [np.array([g, np.log(c0), lq, ls]) for g in (-0.3, 0.0, 0.3) for c0 in (1e7, 1e8, 1e9, 1e10)
            for lq in (-6.0, -3.0, 0.0) for ls in (-3.0, 0.0, 2.0)]


def null_starts():
    return [s[1:] for s in main_starts() if s[0] == 0.0]


ALL = np.arange(n)
fits = {}
fits["main"] = fit("main", ALL, main_starts())
fits["null"] = fit("null", ALL, null_starts())
g, lc0, lq, ls = fits["main"][0]
fits["sq"] = fit("sq", ALL, [np.r_[g, lc0, lq, [ls] * 4], np.r_[0.0, lc0, lq, [ls] * 4]])
fits["len"] = fit("len", ALL, [np.r_[g, d, lc0 + d * lnL.mean(), lq, ls] for d in (-0.5, 0.0, 0.5)])

# self-check: closed-form peak k* = (s/q)^(1/3) matches a dense numeric argmax (test values q=e^-3, s=1)
grid = np.linspace(-10, 10, 200001)
assert abs(grid[np.argmax(rho_s_of_lnk(grid, -3.0, 0.0))] - 1.0) < 1e-3

# diagnostic: profile RMSE over fixed ln q (gamma, c0, s refit) -> where does the peak land, at what cost
prof = []
for lqf in np.arange(-44, 1, 2.0):
    best = None
    for x0 in [np.r_[g, lc0, ls], np.r_[0.3, np.log(1e8), 0.0], np.r_[0.3, np.log(1e9), 2.0], np.r_[0.3, np.log(1e7), -2.0]]:
        r = least_squares(lambda th: (predict("main", np.r_[th[:2], lqf, th[2]]) - Y).ravel(), x0, method="trf",
                          bounds=([-5, -10, -20], [5, 60, 20]))
        if best is None or r.cost < best.cost: best = r
    th = np.r_[best.x[:2], lqf, best.x[2]]
    prof.append({"ln_q_fixed": lqf, "gamma": th[0], "ln_c0": th[1], "ln_s": th[3], "rmse": np.sqrt(2 * best.cost / Y.size),
                 "cstar_at_median_Neff_L": np.exp(ln_cstar("main", th, np.median(lnN)))})
prof = pd.DataFrame(prof); prof.to_csv(os.path.join(R, "profile_over_ln_q.csv"), index=False)

# ---------------- task 1/3/4 bootstrap (same assay resamples for every variant)
boot_idx = rng.integers(0, n, size=(B, n))
draws = {k: [] for k in ("main", "sq", "len")}
for b in range(B):
    for kind in draws:
        th, rmse, st = fit(kind, boot_idx[b], [fits[kind][0]])  # shortcut: warm start only; full multistart if draws look unstable
        draws[kind].append(np.r_[th, rmse, st])
    if b % 200 == 0: print(f"boot {b}/{B}  {time.time()-t0:.0f}s", flush=True)
for kind in draws:
    draws[kind] = pd.DataFrame(draws[kind], columns=NAMES[kind] + ["rmse", "status"])
    draws[kind].insert(0, "draw", range(B))
    draws[kind].to_csv(os.path.join(R, f"bootstrap_draws_{kind}.csv"), index=False)

prow = []
for kind in ("main", "null", "sq", "len"):
    th, rmse, st = fits[kind]
    for j, p in enumerate(NAMES[kind] + ["rmse"]):
        est = th[j] if p != "rmse" else rmse
        rec = {"model": kind, "param": p, "estimate": est, "lsq_status": st}
        if kind in draws:
            v = draws[kind][p].to_numpy()
            rec.update(lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), boot_median=np.median(v))
            if p in ("gamma", "delta"): rec["boot_frac_le_0"] = (v <= 0).mean()
            if p.startswith("ln_"):  # also on the natural scale
                prow.append(rec); rec = {"model": kind, "param": p[3:], "estimate": np.exp(est), "lsq_status": st,
                                         "lo": np.exp(rec["lo"]), "hi": np.exp(rec["hi"]), "boot_median": np.exp(rec["boot_median"])}
        prow.append(rec)
params = pd.DataFrame(prow)
params.to_csv(os.path.join(R, "fit_params.csv"), index=False)

# ---------------- task 2: 5-fold CV over assays; also feeds task 8
folds = np.array_split(rng.permutation(n), 5)
cv_rows, dep_rows = [], []
for f, test in enumerate(folds):
    train = np.setdiff1d(ALL, test)
    thm = fit("main", train, main_starts())[0]; thn = fit("null", train, null_starts())[0]
    pm, pn = predict("main", thm, test), predict("null", thn, test)
    lc = ln_cstar("main", thm, lnN[test]); pick = np.abs(lnC[None, :] - lc[:, None]).argmin(1)
    for i, a in enumerate(test):
        dep_rows.append({"DMS_id": ids[a], "fold": f, "gamma_fold": thm[0], "c_star_pred": np.exp(lc[i]), "pick_c": SIZES[pick[i]],
                         "rule_a_15B": Y[a, 5], "rule_b_650M": Y[a, 3], "rule_c_model": Y[a, pick[i]], "rule_d_oracle": Y[a].max(),
                         "params_c": C[pick[i]], "oracle_size": SIZES[Y[a].argmax()]})
        for j in range(6):
            cv_rows.append({"DMS_id": ids[a], "fold": f, "model_size": SIZES[j], "obs": Y[a, j], "pred_free_gamma": pm[i, j], "pred_gamma0": pn[i, j]})
cv = pd.DataFrame(cv_rows); cv.to_csv(os.path.join(R, "cv_heldout_predictions.csv"), index=False)
dep = pd.DataFrame(dep_rows).set_index("DMS_id").loc[ids]; dep.to_csv(os.path.join(R, "deployment_per_assay.csv"))

se = cv.assign(e_m=(cv.pred_free_gamma - cv.obs) ** 2, e_n=(cv.pred_gamma0 - cv.obs) ** 2).groupby("DMS_id")[["e_m", "e_n"]].sum().loc[ids].to_numpy()
bse_m, bse_n = se[boot_idx, 0], se[boot_idx, 1]
r_m, r_n = np.sqrt(bse_m.sum(1) / (6 * n)), np.sqrt(bse_n.sum(1) / (6 * n))
cvs = pd.DataFrame([{"heldout_rmse_free_gamma": np.sqrt(se[:, 0].sum() / (6 * n)), "free_lo": np.percentile(r_m, 2.5), "free_hi": np.percentile(r_m, 97.5),
                     "heldout_rmse_gamma0": np.sqrt(se[:, 1].sum() / (6 * n)), "null_lo": np.percentile(r_n, 2.5), "null_hi": np.percentile(r_n, 97.5),
                     "diff_free_minus_null": np.sqrt(se[:, 0].sum() / (6 * n)) - np.sqrt(se[:, 1].sum() / (6 * n)),
                     "diff_lo": np.percentile(r_m - r_n, 2.5), "diff_hi": np.percentile(r_m - r_n, 97.5),
                     "frac_assays_free_better": (se[:, 0] < se[:, 1]).mean(),
                     "fold_gammas": "; ".join(f"{x:.3f}" for x in dep.groupby("fold").gamma_fold.first())}])
cvs.to_csv(os.path.join(R, "cv_summary.csv"), index=False)

# ---------------- quartile curves (observed, bootstrap) used by tasks 5-7
def qmeans(idx):
    return np.array([Y[idx][Q[idx] == q].mean(0) for q in range(4)])

Mobs = qmeans(ALL)
Mb = np.stack([qmeans(boot_idx[b]) for b in range(B)])  # B x 4 x 6
Nmed = np.array([np.median(np.exp(lnN[Q == q])) for q in range(4)])

# ---------------- task 5: predicted c* vs observed peak per quartile
old = pd.read_csv(os.path.join(root, "results", "stratified_peaks_summary.csv"))
old = old[(old.family == "ESM2") & (old.group == "MSA_Neff_L_quartile")].set_index("stratum")
dm, ds = draws["main"], draws["sq"]
pk_rows = []
for q in range(4):
    lc_m = ln_cstar("main", fits["main"][0], np.log(Nmed[q]))
    lc_mb = np.array([ln_cstar("main", r, np.log(Nmed[q])) for r in dm[NAMES["main"]].to_numpy()])
    lc_s = ln_cstar("sq", fits["sq"][0], np.log(Nmed[q]), q)
    lc_sb = np.array([ln_cstar("sq", r, np.log(Nmed[q]), q) for r in ds[NAMES["sq"]].to_numpy()])
    near = lambda l: SIZES[np.abs(lnC - l).argmin()]
    pk_rows.append({"quartile": QLAB[q], "n_assays": int((Q == q).sum()), "median_Neff_L": Nmed[q],
                    "obs_peak_217_assays (stratified_peaks_summary)": old.loc[QLAB[q], "peak_model_mean"],
                    "obs_peak_boot_2.5_97.5_index": f"{old.loc[QLAB[q], 'boot_peak_index_2.5pct']}-{old.loc[QLAB[q], 'boot_peak_index_97.5pct']}",
                    "obs_peak_216_assays": SIZES[Mobs[q].argmax()],
                    "pred_cstar_main": np.exp(lc_m), "pred_cstar_main_lo": np.exp(np.percentile(lc_mb, 2.5)), "pred_cstar_main_hi": np.exp(np.percentile(lc_mb, 97.5)),
                    "pred_nearest_main": near(lc_m),
                    "pred_cstar_sq": np.exp(lc_s), "pred_cstar_sq_lo": np.exp(np.percentile(lc_sb, 2.5)), "pred_cstar_sq_hi": np.exp(np.percentile(lc_sb, 97.5)),
                    "pred_nearest_sq": near(lc_s)})
peaks = pd.DataFrame(pk_rows); peaks.to_csv(os.path.join(R, "peaks_pred_vs_obs.csv"), index=False)

# ---------------- task 6: collapse
gam = fits["main"][0][0]
lg = np.log10(C)
def xpeak_var(M, gamma):
    xp = lg[M.argmax(1)] + gamma * np.log10(Nmed)
    return np.var(xp, ddof=1), xp
v0, xp0 = xpeak_var(Mobs, 0.0); v1, xp1 = xpeak_var(Mobs, gam)
vb0 = np.array([xpeak_var(Mb[b], 0.0)[0] for b in range(B)])
vb1 = np.array([xpeak_var(Mb[b], dm.gamma[b])[0] for b in range(B)])
col = pd.DataFrame([{"gamma_used": 0.0, "var_x_peak": v0, "lo": np.percentile(vb0, 2.5), "hi": np.percentile(vb0, 97.5), "x_peaks": "; ".join(f"{x:.3f}" for x in xp0)},
                    {"gamma_used": gam, "var_x_peak": v1, "lo": np.percentile(vb1, 2.5), "hi": np.percentile(vb1, 97.5), "x_peaks": "; ".join(f"{x:.3f}" for x in xp1)},
                    {"gamma_used": "diff (fitted - 0)", "var_x_peak": v1 - v0, "lo": np.percentile(vb1 - vb0, 2.5), "hi": np.percentile(vb1 - vb0, 97.5),
                     "x_peaks": f"boot frac fitted<gamma0: {(vb1 < vb0).mean():.3f}"}])
col.to_csv(os.path.join(R, "collapse_peak_x_variance.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, gg, ttl in [(axes[0], 0.0, "gamma = 0"), (axes[1], gam, f"fitted gamma = {gam:.3f}")]:
    for q in range(4):
        ax.plot(lg + gg * np.log10(Nmed[q]), Mobs[q] / Mobs[q].max(), "-o", color=QCOL[q], lw=2, ms=8,
                label=f"{QLAB[q]}, median N={Nmed[q]:.3g}")
    ax.set_title(ttl); ax.set_xlabel("x = log10(c) + gamma*log10(N_median)"); ax.grid(alpha=.25)
xs = np.linspace(axes[1].get_xlim()[0], axes[1].get_xlim()[1], 400)
_, _, lc0_, lq_, ls_ = unpack("main", fits["main"][0])
mc = rho_s_of_lnk((xs - lc0_ / np.log(10)) * np.log(10), lq_, ls_)
axes[1].plot(xs, mc / mc.max(), color="#52514e", lw=2, ls="--", label="fitted model (normalized)")
axes[0].set_ylabel("quartile mean Spearman / quartile max")
axes[0].legend(fontsize=8, loc="lower right"); axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle(f"Collapse test. Var of peak x across quartiles: {v0:.3f} (gamma=0) vs {v1:.3f} (fitted)")
fig.tight_layout(); fig.savefig(os.path.join(P, "collapse_gamma0_vs_fitted.png"), dpi=150); plt.close(fig)

# ---------------- task 7: observed vs predicted quartile curves
Pm, Ps = predict("main", fits["main"][0]), predict("sq", fits["sq"][0])
qc = []
for q in range(4):
    for j in range(6):
        qc.append({"quartile": QLAB[q], "model_size": SIZES[j], "obs_mean": Mobs[q, j], "obs_lo": np.percentile(Mb[:, q, j], 2.5),
                   "obs_hi": np.percentile(Mb[:, q, j], 97.5), "pred_main": Pm[Q == q, j].mean(), "pred_sq": Ps[Q == q, j].mean()})
qc = pd.DataFrame(qc); qc.to_csv(os.path.join(R, "quartile_curves_obs_vs_pred.csv"), index=False)

fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
for q, ax in enumerate(axes):
    d = qc[qc.quartile == QLAB[q]]
    ax.errorbar(range(6), d.obs_mean, yerr=[np.clip(d.obs_mean - d.obs_lo, 0, None), np.clip(d.obs_hi - d.obs_mean, 0, None)], fmt="o", color=QCOL[q], ms=8, capsize=3, label="observed mean, 95% CI")
    ax.plot(range(6), d.pred_main, "-", color="#52514e", lw=2, label="model: shared s")
    ax.plot(range(6), d.pred_sq, "--", color="#52514e", lw=2, label="model: s per quartile")
    ax.set_xticks(range(6)); ax.set_xticklabels(LAB); ax.set_title(f"{QLAB[q]} (n={int((Q == q).sum())})", fontsize=10); ax.grid(alpha=.25)
axes[0].set_ylabel("mean Spearman across assays"); axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("ESM-2: observed vs fitted quartile-mean curves (bootstrap 95% CI over assays)")
fig.tight_layout(); fig.savefig(os.path.join(P, "fit_quality_quartile_curves.png"), dpi=150); plt.close(fig)

# ---------------- task 8: deployment rules
rules = ["rule_a_15B", "rule_b_650M", "rule_c_model", "rule_d_oracle"]
V = dep[rules].to_numpy(); Vb = V[boot_idx].mean(1)
pc = {"rule_a_15B": np.full(n, C[5]), "rule_b_650M": np.full(n, C[3]), "rule_c_model": dep.params_c.to_numpy(),
      "rule_d_oracle": C[[SIZES.index(s) for s in dep.oracle_size]]}
drows = [{"rule": r, "mean_heldout_spearman": V[:, i].mean(), "lo": np.percentile(Vb[:, i], 2.5), "hi": np.percentile(Vb[:, i], 97.5),
          "mean_params": pc[r].mean()} for i, r in enumerate(rules)]
for a, b_ in [(2, 1), (2, 0), (1, 0)]:
    dd = Vb[:, a] - Vb[:, b_]
    drows.append({"rule": f"{rules[a]} minus {rules[b_]}", "mean_heldout_spearman": V[:, a].mean() - V[:, b_].mean(),
                  "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5)})
pd.DataFrame(drows).to_csv(os.path.join(R, "deployment_rules.csv"), index=False)
picks = dep.pick_c.value_counts().reindex(SIZES, fill_value=0)
pd.DataFrame({"size": SIZES, "rule_c_picks": picks.values, "oracle_picks": dep.oracle_size.value_counts().reindex(SIZES, fill_value=0).values}).to_csv(
    os.path.join(R, "deployment_pick_counts.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("dropped (MSA_Neff_L<=0):", dropped, " n_assays:", n)
print(params.round(4).to_string(index=False))
print(prof.round(4).to_string(index=False))
for k in draws: print(k, "boot status counts:", draws[k].status.value_counts().to_dict())
print(cvs.round(4).T.to_string())
print(peaks.round(3).T.to_string())
print(col.to_string(index=False))
print(qc.round(3).to_string(index=False))
print(pd.DataFrame(drows).round(4).to_string(index=False))
print(pd.read_csv(os.path.join(R, "deployment_pick_counts.csv")).to_string(index=False))
print(f"done {time.time()-t0:.0f}s")

"""Final short brief: what drives the viral effect?  Outcome: g = rho(ESM2 15B) - rho(ESM2 650M).

No model. Loading and bootstrap copied from 08_viral.py (same 216 assays, boot_idx = default_rng(0), v2 folds, percentile CIs).
Usage: python -I 09_whyviral.py <proteingym_dir> [B=2000]
Writes only into results/whyviral/ and plots/whyviral/.
"""
import sys, os
import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
R = os.path.join(root, "results", "whyviral"); P = os.path.join(root, "plots", "whyviral")
os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
TAXA = ["Human", "Eukaryote", "Prokaryote", "Virus"]
TCOL = {"Human": "#2a78d6", "Eukaryote": "#eb6834", "Prokaryote": "#1baf7a", "Virus": "#eda100"}  # categorical slots 1-4, validated
TMRK = {"Human": "o", "Eukaryote": "s", "Prokaryote": "^", "Virus": "D"}  # secondary encoding (2 colours < 3:1 contrast)

# ---------------- data (copied from 08, plus ProGen2 and extra MSA columns)
t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
W = t.pivot(index="DMS_id", columns="model", values="spearman")
meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "MSA_N_eff", "MSA_num_seqs", "taxon", "seq_len", "coarse_selection_type"]]
meta["MSA_len"] = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[meta.index, "MSA_len"]
keep = meta.MSA_Neff_L > 0
W, meta = W[keep], meta[keep]
ids = W.index.to_numpy(); n = len(ids)
Y = W[SIZES].to_numpy()
FOLD = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids].fold.to_numpy(int)
assert n == 216 and not np.isnan(Y).any() and not np.isnan(W[["Progen2_xlarge", "Progen2_base"]].to_numpy()).any()
g = Y[:, 5] - Y[:, 3]
h = (W["Progen2_xlarge"] - W["Progen2_base"]).to_numpy()  # ProGen2 6.4B - 764M
taxon = meta.taxon.to_numpy(); viral = (taxon == "Virus").astype(float); sel = meta.coarse_selection_type.to_numpy()
X_ = {"log10 MSA_num_seqs": np.log10(meta.MSA_num_seqs.to_numpy(float)), "log10 MSA_N_eff": np.log10(meta.MSA_N_eff.to_numpy(float)),
      "log10 MSA_Neff_L": np.log10(meta.MSA_Neff_L.to_numpy(float)),
      "log10 (num_seqs / N_eff)": np.log10(meta.MSA_num_seqs.to_numpy(float) / meta.MSA_N_eff.to_numpy(float))}
lenL = np.log10(meta.seq_len.to_numpy(float))
boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))  # same resamples as 05/07/08


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def ols(X, y): return np.linalg.lstsq(X, y, rcond=None)[0]


def regress(label, cols, y=g, intercept=True):
    """OLS of y on cols (dict name -> array). Bootstrap CIs, adjusted R^2, 5-fold held-out MAE (v2 folds) with CI."""
    names = (["intercept"] if intercept else []) + list(cols)
    X = np.column_stack(([np.ones(n)] if intercept else []) + list(cols.values()))
    est = ols(X, y); bt = np.array([ols(X[b], y[b]) for b in boot_idx]); lo, hi = ci(bt)
    rss, tss, p = ((y - X @ est) ** 2).sum(), ((y - y.mean()) ** 2).sum(), X.shape[1] - 1  # every model has a constant (explicit, or spanned by the 4 taxon dummies)
    adj = 1 - (rss / (n - p - 1)) / (tss / (n - 1))
    pred = np.zeros(n)
    for f in range(5):
        te, tr = FOLD == f, FOLD != f; pred[te] = X[te] @ ols(X[tr], y[tr])
    ae = np.abs(pred - y); mb = ae[boot_idx].mean(1)
    rows = [{"model": label, "term": nm, "coef": est[j], "lo": lo[j], "hi": hi[j], "boot_frac_gt_0": (bt[:, j] > 0).mean(),
             "adj_R2": adj, "heldout_MAE": ae.mean(), "MAE_lo": ci(mb)[0], "MAE_hi": ci(mb)[1]} for j, nm in enumerate(names)]
    return rows, est, bt, ae


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    assert np.allclose(meta.MSA_Neff_L, meta.MSA_N_eff / meta.MSA_len, rtol=0.02, atol=0.01), "Neff_L != N_eff / MSA_len"

    # ---------------- task 1: alternative depth measures
    rows, AE = [], {}
    r0, _, _, AE["intercept only"] = regress("intercept only", {}); rows += r0
    r0, _, _, AE["viral only"] = regress("viral only", {"viral": viral}); rows += r0
    for xn, x in X_.items():
        r0, _, _, AE[xn] = regress(xn, {xn: x}); rows += r0
        r0, _, _, AE[xn + " + viral"] = regress(xn + " + viral", {xn: x, "viral": viral}); rows += r0
    t1 = pd.DataFrame(rows)
    base = AE["log10 MSA_Neff_L"]
    t1["MAE_minus_Neff_L_model"] = t1.model.map(lambda m: AE[m].mean() - base.mean())
    t1["dMAE_lo"] = t1.model.map(lambda m: ci((AE[m] - base)[boot_idx].mean(1))[0])
    t1["dMAE_hi"] = t1.model.map(lambda m: ci((AE[m] - base)[boot_idx].mean(1))[1])
    t1.to_csv(os.path.join(R, "alt_depth_regressions.csv"), index=False)
    print(t1.round(4).to_string(index=False))

    # ---------------- task 2: selection type
    xt = pd.crosstab(meta.taxon, meta.coarse_selection_type, margins=True); xt.to_csv(os.path.join(R, "taxon_by_selection_type.csv"))
    print(xt.to_string())
    STYPES = sorted(set(sel)); REF = pd.Series(sel).value_counts().idxmax()
    dums = {f"sel: {s}": (sel == s).astype(float) for s in STYPES if s != REF}
    r2_, _, _, _ = regress(f"log10 Neff_L + viral + selection dummies (ref = {REF})", {"log10 MSA_Neff_L": X_["log10 MSA_Neff_L"], "viral": viral, **dums})
    r3_, _, _, _ = regress(f"log10 Neff_L + viral + selection dummies + log10 seq_len (ref = {REF})", {"log10 MSA_Neff_L": X_["log10 MSA_Neff_L"], "viral": viral, **dums, "log10 seq_len": lenL})
    t2 = pd.DataFrame(r2_ + r3_); t2.to_csv(os.path.join(R, "selection_type_regression.csv"), index=False)
    srow = []
    for si, s in enumerate(STYPES):
        a = np.flatnonzero(sel == s); bs = a[np.random.default_rng([0, 2, si]).integers(0, len(a), (B, len(a)))]
        av = np.flatnonzero((sel == s) & (viral == 1)); anv = np.flatnonzero((sel == s) & (viral == 0))
        srow.append({"selection_type": s, "n_assays": len(a), "n_viral": len(av), "mean_g": g[a].mean(), "lo": ci(g[bs].mean(1))[0], "hi": ci(g[bs].mean(1))[1],
                     "mean_g_viral": g[av].mean() if len(av) else np.nan, "mean_g_nonviral": g[anv].mean()})
        for nm, grp in (("viral", av), ("nonviral", anv)):  # subgroup CIs (resampled within subgroup)
            if len(grp) > 1:
                m = g[grp[np.random.default_rng([0, 2, si, len(grp)]).integers(0, len(grp), (B, len(grp)))]].mean(1)
                srow[-1][f"{nm}_lo"], srow[-1][f"{nm}_hi"] = ci(m)
    t2b = pd.DataFrame(srow); t2b.to_csv(os.path.join(R, "mean_g_by_selection_type.csv"), index=False)
    print(t2.round(4).to_string(index=False)); print(t2b.round(4).to_string(index=False))

    # ---------------- task 3: within viral
    vi = np.flatnonzero(viral == 1); vb = vi[np.random.default_rng([0, 3]).integers(0, len(vi), (B, len(vi)))]
    def corr(x, y): return np.corrcoef(x, y)[0, 1]
    def rank(v): return np.argsort(np.argsort(v, axis=-1), axis=-1)
    crow = []
    for xn, x in [("log10 MSA_Neff_L", X_["log10 MSA_Neff_L"]), ("log10 seq_len", lenL), ("log10 MSA_num_seqs", X_["log10 MSA_num_seqs"])]:
        pb = np.array([corr(x[b], g[b]) for b in vb]); sb = np.array([corr(rank(x[b]), rank(g[b])) for b in vb])
        crow.append({"variable": xn, "n": len(vi), "pearson_r": corr(x[vi], g[vi]), "lo": ci(pb)[0], "hi": ci(pb)[1],
                     "spearman_rho": corr(rank(x[vi]), rank(g[vi])), "s_lo": ci(sb)[0], "s_hi": ci(sb)[1]})
    t3 = pd.DataFrame(crow); t3.to_csv(os.path.join(R, "within_viral_correlations.csv"), index=False)
    gv = g[vi]; srt = np.sort(gv)[::-1]
    unif = {"n": len(vi), "mean_g": gv.mean(), "lo": ci(g[vb].mean(1))[0], "hi": ci(g[vb].mean(1))[1], "median_g": np.median(gv),
            "median_lo": ci(np.median(g[vb], 1))[0], "median_hi": ci(np.median(g[vb], 1))[1], "n_g_gt_0": int((gv > 0).sum()),
            "mean_g_drop_top3": srt[3:].mean(), "mean_g_drop_top5": srt[5:].mean(), "share_of_total_gain_from_top3": srt[:3].sum() / gv.sum(),
            **{f"drop_top{k}_{e}": v for k in (3, 5) for e, v in zip(("lo", "hi"), ci(np.sort(g[vb], 1)[:, :-k].mean(1)))},
            "mean_g_nonviral": g[viral == 0].mean()}
    pd.DataFrame([unif]).to_csv(os.path.join(R, "within_viral_uniformity.csv"), index=False)
    pv = pd.DataFrame({"DMS_id": ids[vi], "g_15B_minus_650M": gv, "rho_650M": Y[vi, 3], "rho_15B": Y[vi, 5], "MSA_Neff_L": meta.MSA_Neff_L.to_numpy()[vi],
                       "MSA_num_seqs": meta.MSA_num_seqs.to_numpy()[vi], "seq_len": meta.seq_len.to_numpy()[vi], "selection_type": sel[vi],
                       "progen2_gain_xlarge_minus_base": h[vi]}).sort_values("g_15B_minus_650M", ascending=False)
    pv.to_csv(os.path.join(R, "viral_per_assay_g.csv"), index=False)
    print(t3.round(4).to_string(index=False)); print(pd.Series(unif).round(4).to_string()); print(pv.round(3).to_string(index=False))

    # ---------------- task 4: all four taxa (no intercept: one intercept per taxon) with each depth measure
    TD = {f"taxon: {tx}": (taxon == tx).astype(float) for tx in TAXA}
    rows4, pair_rows, fits4 = [], [], {}
    for xn, x in X_.items():
        r0, est, bt, _ = regress(f"{xn} + 4 taxon intercepts", {xn: x, **TD}, intercept=False); rows4 += r0
        fits4[xn] = est
        for i in range(4):
            for j in range(i + 1, 4):
                d = bt[:, 1 + j] - bt[:, 1 + i]
                pair_rows.append({"depth_variable": xn, "contrast": f"{TAXA[j]} - {TAXA[i]}", "diff": est[1 + j] - est[1 + i], "lo": ci(d)[0], "hi": ci(d)[1], "boot_frac_gt_0": (d > 0).mean()})
    t4, t4p = pd.DataFrame(rows4), pd.DataFrame(pair_rows)
    t4.to_csv(os.path.join(R, "taxon_regression.csv"), index=False); t4p.to_csv(os.path.join(R, "taxon_pairwise.csv"), index=False)
    tmean = pd.DataFrame([{"taxon": tx, "n": int((taxon == tx).sum()), "mean_g": g[taxon == tx].mean(),
                           "lo": ci(np.array([g[b][taxon[b] == tx].mean() for b in boot_idx]))[0], "hi": ci(np.array([g[b][taxon[b] == tx].mean() for b in boot_idx]))[1]} for tx in TAXA])
    tmean.to_csv(os.path.join(R, "mean_g_by_taxon.csv"), index=False)
    print(t4.round(4).to_string(index=False)); print(t4p.round(4).to_string(index=False)); print(tmean.round(4).to_string(index=False))

    # ---------------- task 5: ProGen2 xlarge - base, side by side with ESM-2
    rows5 = []
    for fam, y in [("ESM2 15B - 650M", g), ("ProGen2 xlarge - base", h)]:
        V, NV = viral == 1, viral == 0
        mv = np.array([y[b][V[b]].mean() for b in boot_idx]); mn = np.array([y[b][NV[b]].mean() for b in boot_idx])
        cb = np.array([corr(X_["log10 MSA_Neff_L"][b], y[b]) for b in boot_idx])
        r0, est, bt, _ = regress(fam, {"log10 MSA_Neff_L": X_["log10 MSA_Neff_L"], "viral": viral}, y=y)
        rows5.append({"gain": fam, "mean_viral": y[V].mean(), "v_lo": ci(mv)[0], "v_hi": ci(mv)[1], "mean_nonviral": y[NV].mean(), "nv_lo": ci(mn)[0], "nv_hi": ci(mn)[1],
                      "diff_viral_minus_nonviral": y[V].mean() - y[NV].mean(), "d_lo": ci(mv - mn)[0], "d_hi": ci(mv - mn)[1],
                      "corr_with_log10_Neff_L": corr(X_["log10 MSA_Neff_L"], y), "c_lo": ci(cb)[0], "c_hi": ci(cb)[1],
                      "viral_coef_given_depth": est[2], "vc_lo": ci(bt[:, 2])[0], "vc_hi": ci(bt[:, 2])[1]})
    gb = np.array([corr(g[b], h[b]) for b in boot_idx])
    rows5.append({"gain": "corr(ESM2 gain, ProGen2 gain) across assays", "corr_with_log10_Neff_L": corr(g, h), "c_lo": ci(gb)[0], "c_hi": ci(gb)[1]})
    t5 = pd.DataFrame(rows5); t5.to_csv(os.path.join(R, "progen2_comparison.csv"), index=False)
    print(t5.round(4).T.to_string())

    # ---------------- figure: g vs log10 Neff_L, task-4 fit (common slope, taxon intercepts)
    est = fits4["log10 MSA_Neff_L"]; x = X_["log10 MSA_Neff_L"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axhline(0, color="#52514e", lw=1)
    for i, tx in enumerate(TAXA):
        s = taxon == tx
        ax.scatter(x[s], g[s], s=30, marker=TMRK[tx], color=TCOL[tx], alpha=0.8, edgecolors="#ffffff", linewidths=0.6, label=f"{tx} (n={s.sum()})")
        xx = np.array([x[s].min(), x[s].max()]); yy = est[1 + i] + est[0] * xx
        ax.plot(xx, yy, "-", color=TCOL[tx], lw=2.2)
    ends = sorted([(est[1 + i] + est[0] * x.max(), tx) for i, tx in enumerate(TAXA)], reverse=True)  # end labels, stacked >= 0.03 apart
    ly = []
    for yv, tx in ends:
        ly.append(min(yv, ly[-1] - 0.03) if ly else yv)
        ax.text(x.max() + 0.15, ly[-1], tx, va="center", fontsize=9, color="#2b2b2a")
    xt_ = [0.01, 0.1, 1, 10, 100, 1000, 10000]; ax.set_xticks(np.log10(xt_)); ax.set_xticklabels([f"{v:g}" for v in xt_])
    ax.set_xlim(x.min() - 0.2, x.max() + 0.9)
    ax.set_xlabel("MSA_Neff_L (log scale)"); ax.set_ylabel("g = Spearman(15B) - Spearman(650M)")
    ax.set_title(f"Gain from 15B over 650M by taxon (lines: common slope {est[0]:+.3f} per decade, one intercept per taxon)", fontsize=10)
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(P, "gain_by_taxon.png"), dpi=150); plt.close(fig)
    print("done")

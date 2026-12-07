"""Short brief: is "viral" just "shallow"?  Outcome: per-assay gain g = rho(15B) - rho(650M).

No model. Data loading and bootstrap copied from 05/07 (data block, v2 folds, boot_idx = default_rng(0), percentile CIs).
Usage: python -I 08_viral.py <proteingym_dir> [B=2000]
Writes only into results/viral/ and plots/viral/.
"""
import sys, os
import numpy as np
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SIZES = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
LAB = ["8M", "35M", "150M", "650M", "3B", "15B"]
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9])
R = os.path.join(root, "results", "viral"); P = os.path.join(root, "plots", "viral")
os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)

# ---------------- data (copied from 05)
t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
t = t[t.family == "ESM2"]
W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES]
meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "Neff_L_quartile", "taxon", "seq_len"]]
keep = meta.MSA_Neff_L > 0
W, meta = W[keep], meta[keep]
ids = W.index.to_numpy(); Y = W.to_numpy(); n = len(Y)
N = meta.MSA_Neff_L.to_numpy(float); viral = (meta.taxon == "Virus").to_numpy(); Q1 = (meta.Neff_L_quartile == "Q1 (lowest Neff/L)").to_numpy()
L = meta.seq_len.to_numpy(float)
FOLD = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids].fold.to_numpy(int)
assert n == 216 and Y.shape == (n, 6) and not np.isnan(Y).any()
g = Y[:, 5] - Y[:, 3]; y650, y15 = Y[:, 3], Y[:, 5]
Q1_EDGE = pd.read_csv(os.path.join(root, "results", "Neff_L_quartile_edges.csv")).iloc[0].Neff_L_hi  # Q1 = Neff_L <= 2.15
boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))  # same resamples as 05/07
CNT = np.array([np.bincount(b, minlength=n) for b in boot_idx])  # (B, n) resample counts


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def ols(X, y): return np.linalg.lstsq(X, y, rcond=None)[0]


def best_threshold(idx):
    """Rule: 15B if Neff_L < thr else 650M. Best thr on assays idx (duplicates allowed); thr = geometric midpoint of the gap.
    Returns thr (0 = always 650M, inf = always 15B) and the mean Spearman it achieves on idx. First maximum wins."""
    o = idx[np.argsort(N[idx], kind="stable")]; Ns = N[o]
    cg = np.r_[0.0, np.cumsum(g[o])]  # gain from giving 15B to the k shallowest
    ok = np.flatnonzero(np.r_[True, Ns[1:] != Ns[:-1], True])
    k = ok[np.argmax(cg[ok])]
    thr = 0.0 if k == 0 else (np.inf if k == len(o) else np.sqrt(Ns[k - 1] * Ns[k]))
    return thr, (y650[o].sum() + cg[k]) / len(o)


def rule_value(thr): return np.where(N < thr, y15, y650)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

    # self-check: best_threshold equals brute force over all full-data gaps
    us = np.unique(N); cand = np.r_[0.0, np.sqrt(us[1:] * us[:-1]), np.inf]
    brute = np.array([rule_value(c).mean() for c in cand])
    thr_opt, val_opt = best_threshold(np.arange(n))
    assert np.isclose(val_opt, brute.max()) and np.isclose(rule_value(thr_opt).mean(), val_opt)

    # ---------------- task 1: decomposition
    x1, xv, xl = np.log10(N), viral.astype(float), np.log10(L)
    specs = {"g ~ viral": [xv], "g ~ log10 Neff_L + viral": [x1, xv], "g ~ log10 Neff_L + viral + log10 seq_len": [x1, xv, xl]}
    names = {0: "log10_Neff_L", 1: "viral", 2: "log10_seq_len"}
    rows = []
    for spec, cols in specs.items():
        X = np.column_stack([np.ones(n)] + cols)
        est = ols(X, g); bt = np.array([ols(X[b], g[b]) for b in boot_idx]); lo, hi = ci(bt)
        terms = ["intercept"] + (["viral"] if spec == "g ~ viral" else [names[i] for i in range(len(cols))])
        r2 = 1 - ((g - X @ est) ** 2).sum() / ((g - g.mean()) ** 2).sum()
        for j, term in enumerate(terms):
            rows.append({"model": spec, "term": term, "coef": est[j], "lo": lo[j], "hi": hi[j], "boot_frac_gt_0": (bt[:, j] > 0).mean(), "R2": r2})
    reg = pd.DataFrame(rows); reg.to_csv(os.path.join(R, "decomposition.csv"), index=False)
    print(reg.round(4).to_string(index=False))

    # ---------------- task 2: matched comparison (range match as briefed + depth-reweighted match)
    vi, nvi = np.flatnonzero(viral), np.flatnonzero(~viral)
    inr = nvi[(N[nvi] >= N[vi].min()) & (N[nvi] <= N[vi].max())]
    edges = np.quantile(np.log10(N[vi]), [0.25, 0.5, 0.75])
    bin_of = lambda a: np.searchsorted(edges, np.log10(N[a]), side="right")
    def rew_mean(a):  # non-viral mean of g with each viral depth quartile weighted equally (= viral depth mix)
        b = bin_of(a); return np.mean([g[a][b == q].mean() for q in range(4)])
    rng2 = np.random.default_rng([0, 2])
    vb = np.array([g[rng2.choice(vi, len(vi))].mean() for _ in range(B)])
    mb = np.array([g[rng2.choice(inr, len(inr))].mean() for _ in range(B)])
    wb = np.array([rew_mean(rng2.choice(inr, len(inr))) for _ in range(B)])
    m_rows = [{"group": "viral", "n_assays": len(vi), "Neff_L_range": f"{N[vi].min():.2f}-{N[vi].max():.2f}", "median_Neff_L": np.median(N[vi]), "mean_g": g[vi].mean(), "lo": ci(vb)[0], "hi": ci(vb)[1]},
              {"group": "non-viral, Neff_L within viral range", "n_assays": len(inr), "Neff_L_range": f"{N[inr].min():.2f}-{N[inr].max():.2f}", "median_Neff_L": np.median(N[inr]), "mean_g": g[inr].mean(), "lo": ci(mb)[0], "hi": ci(mb)[1]},
              {"group": "non-viral in range, reweighted to viral depth quartiles", "n_assays": len(inr), "Neff_L_range": "", "median_Neff_L": np.nan, "mean_g": rew_mean(inr), "lo": ci(wb)[0], "hi": ci(wb)[1],
               "bin_counts_nonviral": str(np.bincount(bin_of(inr), minlength=4).tolist())},
              {"group": "difference viral - range-matched", "n_assays": np.nan, "mean_g": g[vi].mean() - g[inr].mean(), "lo": ci(vb - mb)[0], "hi": ci(vb - mb)[1], "boot_frac_gt_0": (vb > mb).mean()},
              {"group": "difference viral - reweighted", "n_assays": np.nan, "mean_g": g[vi].mean() - rew_mean(inr), "lo": ci(vb - wb)[0], "hi": ci(vb - wb)[1], "boot_frac_gt_0": (vb > wb).mean()}]
    match = pd.DataFrame(m_rows); match.to_csv(os.path.join(R, "matched_comparison.csv"), index=False)
    print(match.round(4).to_string(index=False))

    # ---------------- task 3: threshold scan
    V = np.stack([rule_value(c) for c in cand], 1)  # (n, n_cand)
    curve_b = CNT @ V / n
    lo_c, hi_c = ci(curve_b)
    scan = pd.DataFrame({"threshold_Neff_L": cand, "n_assays_15B": (N[:, None] < cand[None, :]).sum(0), "mean_spearman": V.mean(0), "lo": lo_c, "hi": hi_c})
    scan.to_csv(os.path.join(R, "threshold_scan.csv"), index=False)
    bthr = np.array([best_threshold(b)[0] for b in boot_idx])
    def summarise(label, v, thr_label, thr_lo=np.nan, thr_hi=np.nan):
        vbs = CNT @ v / n; d6, d15 = vbs - CNT @ y650 / n, vbs - CNT @ y15 / n
        nb = int((N < thr_label).sum()) if np.isfinite(thr_label) else n
        return {"rule": label, "threshold_Neff_L": thr_label, "thr_lo": thr_lo, "thr_hi": thr_hi, "n_assays_15B": nb, "mean_spearman": v.mean(), "lo": ci(vbs)[0], "hi": ci(vbs)[1],
                "diff_vs_650M": v.mean() - y650.mean(), "d650_lo": ci(d6)[0], "d650_hi": ci(d6)[1], "diff_vs_15B": v.mean() - y15.mean(), "d15_lo": ci(d15)[0], "d15_hi": ci(d15)[1],
                "mean_params": (nb * 15e9 + (n - nb) * 650e6) / n}
    t3 = pd.DataFrame([summarise("optimum (in-sample)", rule_value(thr_opt), thr_opt, *ci(bthr)),
                       summarise("Q1 boundary (15B if Neff_L <= 2.15)", np.where(Q1, y15, y650), np.sqrt(Q1_EDGE * N[N > Q1_EDGE].min())),
                       summarise("always 650M", y650, 0.0), summarise("always 15B", y15, np.inf)])
    t3["boot_frac_thr_le_Q1_edge"] = [(bthr <= Q1_EDGE).mean(), np.nan, np.nan, np.nan]
    t3["boot_median_thr"] = [np.median(bthr), np.nan, np.nan, np.nan]
    t3.to_csv(os.path.join(R, "threshold_optimum.csv"), index=False)
    pd.DataFrame({"draw": np.arange(B), "best_threshold": bthr}).to_csv(os.path.join(R, "threshold_bootstrap.csv"), index=False)
    print(t3.round(4).T.to_string())

    # ---------------- task 4: held-out threshold (v2 folds)
    ho = np.zeros(n); frow = []
    for f in range(5):
        te, tr = np.flatnonzero(FOLD == f), np.flatnonzero(FOLD != f)
        thr, v_tr = best_threshold(tr); ho[te] = np.where(N[te] < thr, y15[te], y650[te])
        frow.append({"fold": f, "n_test": len(te), "threshold_Neff_L": thr, "train_mean_spearman": v_tr, "n_test_15B": int((N[te] < thr).sum())})
    hb = CNT @ ho / n; d6, d15 = hb - CNT @ y650 / n, hb - CNT @ y15 / n
    p15 = sum(r["n_test_15B"] for r in frow)
    t4 = pd.DataFrame([{"rule": "held-out threshold", "mean_spearman": ho.mean(), "lo": ci(hb)[0], "hi": ci(hb)[1],
                        "diff_vs_650M": ho.mean() - y650.mean(), "d650_lo": ci(d6)[0], "d650_hi": ci(d6)[1],
                        "diff_vs_15B": ho.mean() - y15.mean(), "d15_lo": ci(d15)[0], "d15_hi": ci(d15)[1],
                        "n_assays_15B": p15, "mean_params": (p15 * 15e9 + (n - p15) * 650e6) / n}])
    t4.to_csv(os.path.join(R, "heldout_threshold.csv"), index=False); pd.DataFrame(frow).to_csv(os.path.join(R, "heldout_threshold_per_fold.csv"), index=False)
    print(t4.round(4).T.to_string()); print(pd.DataFrame(frow).round(3).to_string(index=False))

    # ---------------- task 5: size curves, viral and Q1
    crow = []
    for gi, (grp, sel) in enumerate([("Virus", viral), ("Q1 (lowest Neff/L)", Q1), ("Virus and Q1", viral & Q1), ("all", np.ones(n, bool))]):
        a = np.flatnonzero(sel); bs = a[np.random.default_rng([0, 5, gi]).integers(0, len(a), (B, len(a)))]
        Mb = Y[bs].mean(1); m = Y[a].mean(0); lo, hi = ci(Mb)
        for j in range(6):
            rec = {"group": grp, "n_assays": len(a), "size": LAB[j], "mean_spearman": m[j], "lo": lo[j], "hi": hi[j]}
            if j > 0: d = Mb[:, j] - Mb[:, j - 1]; rec.update(step_vs_prev=m[j] - m[j - 1], step_lo=ci(d)[0], step_hi=ci(d)[1], boot_frac_step_gt_0=(d > 0).mean())
            crow.append(rec)
        crow.append({"group": grp, "n_assays": len(a), "size": "best size (bootstrap share)", "mean_spearman": np.nan,
                     **{f"share_best_{LAB[j]}": (Mb.argmax(1) == j).mean() for j in range(6)}})
    curves = pd.DataFrame(crow); curves.to_csv(os.path.join(R, "size_curves_viral_Q1.csv"), index=False)
    print(curves.round(4).to_string(index=False))

    # ---------------- figure
    lg = np.linspace(np.log10(N.min()) - 0.4, np.log10(N.max()) + 0.4, 600); tg = 10 ** lg
    Vg = (N[:, None] < tg[None, :]) * y15[:, None] + (N[:, None] >= tg[None, :]) * y650[:, None]
    yg = Vg.mean(0); glo, ghi = ci(CNT @ Vg / n)
    col = "#1c5cab"
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.fill_between(lg, glo, ghi, color=col, alpha=0.18, lw=0, step=None, label="95% bootstrap CI")
    ax.plot(lg, yg, "-", color=col, lw=2, label="rule: 15B if Neff_L < threshold, else 650M")
    ax.axhline(y650.mean(), color="#52514e", ls="--", lw=1.3, label=f"always 650M ({y650.mean():.3f})")
    ax.axhline(y15.mean(), color="#52514e", ls=":", lw=1.6, label=f"always 15B ({y15.mean():.3f})")
    ax.axvline(np.log10(Q1_EDGE), color="#86b6ef", lw=1.3, label=f"Q1 boundary (Neff_L = {Q1_EDGE})")
    ax.plot(np.log10(thr_opt), val_opt, "o", color=col, ms=9, mec="#ffffff", mew=1.5, label=f"optimum: Neff_L < {thr_opt:.2f} -> {val_opt:.3f}")
    blo, bhi = ci(bthr); ax.hlines(val_opt + 0.004, np.log10(blo), np.log10(bhi), color=col, lw=3, alpha=0.6, label=f"95% CI of optimum threshold [{blo:.2f}, {bhi:.2f}]")
    xt = [0.01, 0.1, 1, 10, 100, 1000, 10000]; ax.set_xticks(np.log10(xt)); ax.set_xticklabels([f"{v:g}" for v in xt])
    ax.set_xlim(lg[0], lg[-1]); ax.set_xlabel("Neff_L switch threshold (log scale)"); ax.set_ylabel("mean Spearman, all 216 assays")
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower left"); ax.set_title("Where to switch from 650M to 15B")
    fig.tight_layout(); fig.savefig(os.path.join(P, "switch_threshold.png"), dpi=150); plt.close(fig)
    print("done")

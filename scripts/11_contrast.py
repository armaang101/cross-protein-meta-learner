"""Brief: training-free size-contrast score (ESM-2, transfer to ProGen2).

Per assay (labels never used): z-score each size's scores, PCA on the correlation matrix (copied from 10_decomp.py),
standardised PC scores T (unit variance). Sign convention as in 10: PC1 loadings sum > 0; PC2 largest-model end positive.
Every candidate score is evaluated per assay as Spearman with DMS_score over a parameter grid; the parameter (w, lambda,
pair, S) is then chosen on the 4 training folds only (v2 folds) and read off on the held-out fold.
Bootstrap: 2,000 assay resamples, seed 0 (boot_idx = default_rng(0), as in 05-10), folds held fixed.
Usage: python -I 11_contrast.py <proteingym_dir> [B=2000]
Writes only into results/contrast/ and plots/contrast/.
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
C = np.array([8e6, 35e6, 150e6, 650e6, 3e9, 15e9])
PG = ["Progen2_small", "Progen2_medium", "Progen2_base", "Progen2_large", "Progen2_xlarge"]
PLAB = ["small", "medium", "base", "large", "xlarge"]
PC_ = np.array([151e6, 764e6, 764e6, 2.7e9, 6.4e9])
E2P = {0: 0, 1: 0, 2: 0, 3: 2, 4: 3, 5: 4}  # ESM size -> ProGen2 size nearest in log params (650M -> base, as the brief names base)
WE = np.round(np.arange(-1, 2.0001, 0.05), 2)   # w grid for (e), (g)
WL = np.round(np.arange(0, 1.5001, 0.05), 2)    # lambda grid for (f)
PAIRS = [(L, S) for L in range(6) for S in range(L)]
GS = [0, 1, 2, 3, 4]                             # S for (g): z650 + w (z15 - zS)
PPAIRS = [(L, S) for L in range(5) for S in range(L)]
PGS = [0, 1, 2, 3]
QLAB = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
TAXA = ["Human", "Eukaryote", "Prokaryote", "Virus"]
TCOL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; TMK = ["o", "s", "^", "D"]
WORKERS = min(8, os.cpu_count() or 1)  # each worker holds one assay x <=61-column block; 16 ran out of memory
R = os.path.join(root, "results", "contrast"); P = os.path.join(root, "plots", "contrast")


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def rcorr(a, b):
    """Pearson between columns of a (m,p) and vector b (m,) -> (p,)"""
    a = a - a.mean(0); b = b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum())


def pca_scores(X):
    """z-score, correlation PCA (as 10_decomp.assay_stats); returns Z, standardised PC scores T (sign-fixed), loadings L"""
    Z = (X - X.mean(0)) / X.std(0)
    lam, V = np.linalg.eigh(np.corrcoef(Z.T)); o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
    k = V.shape[0]
    for j in range(k):
        flip = V[:, 0].sum() < 0 if j == 0 else (V[k - 1, 1] - V[0, 1] < 0 if j == 1 else V[np.abs(V[:, j]).argmax(), j] < 0)
        if flip: V[:, j] = -V[:, j]
    return Z, Z @ V / np.sqrt(np.clip(lam, 1e-12, None)), V * np.sqrt(np.clip(lam, 0, None))


def spear(blocks, ry):
    """blocks: iterable of (m, p) score blocks, built lazily so only one is in memory"""
    return np.concatenate([rcorr(rankdata(b, axis=0), ry) for b in blocks])


def assay_worker(args):
    Xe, Xp, y = args
    ry = rankdata(y)
    Z, T, _ = pca_scores(Xe)
    r = spear(chain([Z, Z.mean(1, keepdims=True), T[:, [0]] + T[:, [1]] * WE[None, :]], (Z[:, [L]] - Z[:, [S]] * WL[None, :] for L, S in PAIRS),
                    (Z[:, [3]] + (Z[:, [5]] - Z[:, [S]]) * WE[None, :] for S in GS)), ry); i = 0
    out = {"single": r[i:i + 6]}; i += 6
    out["uniform"] = r[i]; i += 1
    out["E"] = r[i:i + len(WE)]; i += len(WE)
    out["F"] = r[i:i + len(PAIRS) * len(WL)].reshape(len(PAIRS), len(WL)); i += len(PAIRS) * len(WL)
    out["G"] = r[i:i + len(GS) * len(WE)].reshape(len(GS), len(WE))
    Zp, Tp, Lp = pca_scores(Xp)
    r = spear(chain([Zp, Tp[:, [0]] + Tp[:, [1]] * WE[None, :]], (Zp[:, [L]] - Zp[:, [S]] * WL[None, :] for L, S in PPAIRS),
                    (Zp[:, [2]] + (Zp[:, [4]] - Zp[:, [S]]) * WE[None, :] for S in PGS)), ry); i = 0
    out["p_single"] = r[i:i + 5]; i += 5
    out["p_E"] = r[i:i + len(WE)]; i += len(WE)
    out["p_F"] = r[i:i + len(PPAIRS) * len(WL)].reshape(len(PPAIRS), len(WL)); i += len(PPAIRS) * len(WL)
    out["p_G"] = r[i:i + len(PGS) * len(WE)].reshape(len(PGS), len(WE))
    out["p_L2"] = Lp[:, 1]
    return out


def proteingym_agg(df, m):
    """Official ProteinGym aggregation (copied from 02): mean within UniProt x selection type, then type, then across types."""
    a = df.groupby(["coarse_selection_type", "UniProt_ID"])[m].mean()
    return a.groupby(level=0).mean().mean()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)

    # ---------------- data (same filter as 10)
    t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
    W = t.pivot(index="DMS_id", columns="model", values="spearman")[SIZES + PG]
    meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W.index, ["MSA_Neff_L", "Neff_L_quartile", "taxon", "coarse_selection_type", "UniProt_ID"]]
    keep = meta.MSA_Neff_L > 0; W, meta = W[keep], meta[keep]
    ids = W.index.to_numpy(); n = len(ids)
    Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
    fold = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    d = pd.read_csv(os.path.join(root, "data", "esm2_progen2_scores_subset.csv.gz"), usecols=["DMS_id", "DMS_score"] + SIZES + PG)
    d = d[d.DMS_id.isin(set(ids))]
    assert n == 216 and d.DMS_id.nunique() == n and not d.isna().any().any() and sorted(set(fold)) == [0, 1, 2, 3, 4]
    G_ = {k: v for k, v in d.groupby("DMS_id", sort=False)}
    jobs = [(G_[a][SIZES].to_numpy(float), G_[a][PG].to_numpy(float), G_[a].DMS_score.to_numpy(float)) for a in ids]
    with Pool(WORKERS) as pool: S = pool.map(assay_worker, jobs, chunksize=1)
    A_ = {k: np.array([s[k] for s in S]) for k in S[0]}
    assert np.allclose(A_["single"], W[SIZES].to_numpy(), atol=1e-6) and np.allclose(A_["p_single"], W[PG].to_numpy(), atol=1e-6), "Spearman != per_assay csv"
    dec = pd.read_csv(os.path.join(root, "results", "decomp", "per_assay_decomposition.csv")).set_index("DMS_id").loc[ids]
    w0, w1 = int(np.where(WE == 0)[0][0]), int(np.where(WE == 1)[0][0])
    assert np.allclose(A_["E"][:, w0], dec.rho_PC1, atol=1e-9), "PC1 rho != 10_decomp"
    assert np.allclose(A_["F"][:, PAIRS.index((5, 3)), 0], A_["single"][:, 5]) and np.allclose(A_["G"][:, 3, w1], A_["single"][:, 5], atol=1e-5)  # float noise re-breaks ties
    nanrep = {k: [ids[i] for i in np.where(np.isnan(v.reshape(n, -1)).any(1))[0]] for k, v in A_.items()}
    print("assays with any NaN cell:", {k: v for k, v in nanrep.items() if v}, flush=True)
    # SPG1_STRSG_Wu_2016: Progen2_large == Progen2_xlarge in the source file, so xlarge - 1.0*large is constant; a constant score ranks nothing -> Spearman 0
    assert {k: v for k, v in nanrep.items() if v} == {"p_F": ["SPG1_STRSG_Wu_2016"]}, "unexpected NaN Spearman cell"
    print("NaN p_F cells set to 0:", np.isnan(A_["p_F"]).sum(), [(PLAB[PPAIRS[j][0]], PLAB[PPAIRS[j][1]], WL[l]) for _, j, l in zip(*np.where(np.isnan(A_["p_F"])))]); A_["p_F"] = np.nan_to_num(A_["p_F"])
    print("variants:", len(d), " assays:", n, " ProGen2 PC2 xlarge-end loading > 0 in", int((A_["p_L2"][:, 4] > 0).sum()), "assays", flush=True)

    # ---------------- bootstrap machinery (assay resamples, folds fixed)
    boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    CNT = np.array([np.bincount(b, minlength=n) for b in boot_idx]).astype(float)
    def bmean(x, mask=None):
        m = np.ones(n, bool) if mask is None else mask; w = CNT * m[None, :]; return x[m].mean(), (w @ x) / w.sum(1)
    def summ(x, base=None, mask=None, **kw):
        pt, bt = bmean(x, mask); o = {"mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], **kw}
        if base is not None:
            pd_, bd = bmean(x - base, mask); o.update({"diff": pd_, "diff_lo": ci(bd)[0], "diff_hi": ci(bd)[1]})
        return o

    # ---------------- CV: choose on training folds, read off held-out
    def cv(grid):
        """grid (n, ...) per-assay Spearman over parameter cells -> held-out (n,), chosen flat index per fold (0..4)"""
        g = grid.reshape(n, -1); ho = np.empty(n); ch = {}
        for k in range(5):
            tr, te = fold != k, fold == k
            j = int(np.argmax(g[tr].mean(0))); ch[k] = j; ho[te] = g[te, j]  # train-only choice
        return ho, ch
    a650 = A_["single"][:, 3]
    hoE, chE = cv(A_["E"]); hoF, chF = cv(A_["F"]); hoG, chG = cv(A_["G"])
    fsize = lambda j: (PAIRS[j // len(WL)], WL[j % len(WL)]); gsize = lambda j: (GS[j // len(WE)], WE[j % len(WE)])

    # task 0 gate
    g0 = summ(hoE, a650)
    gate = (g0["diff_lo"] > 0) and (g0["diff"] >= 0.01)
    pd.DataFrame([{"rule": "(e) PC1 + w*PC2, w chosen on training folds", "folds_w": ";".join(f"{k}:{WE[j]:.2f}" for k, j in chE.items()), **g0,
                   "gate_pass": gate}]).to_csv(os.path.join(R, "task0_gate.csv"), index=False)
    print("GATE", g0, "pass" if gate else "FAIL", flush=True)

    # task 1 candidates
    union = lambda sets: sorted(set().union(*sets))
    rules = {"(a) 650M alone": (a650, [3]), "(b) 15B alone": (A_["single"][:, 5], [5]), "(c) uniform average of six z-scores": (A_["uniform"], list(range(6))),
             "(d) PC1 alone": (A_["E"][:, w0], list(range(6))), "(e) PC1 + w*PC2": (hoE, list(range(6))),
             "(f) z(L) - lambda*z(S)": (hoF, union([{fsize(j)[0][0], fsize(j)[0][1]} if fsize(j)[1] > 0 else {fsize(j)[0][0]} for j in chF.values()])),
             "(g) z(650M) + w*(z(15B) - z(S))": (hoG, union([{3, 5, gsize(j)[0]} if gsize(j)[1] != 0 else {3} for j in chG.values()])),
             "(h) oracle best single size per assay [upper bound]": (A_["single"].max(1), list(range(6)))}
    t1 = pd.DataFrame([{"rule": k, **summ(v, a650), "sizes_required": "+".join(LAB[i] for i in s), "params_billion": C[s].sum() / 1e9} for k, (v, s) in rules.items()])
    t1.to_csv(os.path.join(R, "task1_candidates.csv"), index=False); print(t1.round(4).to_string(index=False))
    cand = [k for k in rules if k[1] in "bcdefg"]
    best = max(cand, key=lambda k: rules[k][0].mean()); hb = rules[best][0]
    print("best rule:", best, flush=True)

    # task 4: compute + leaderboard context (local official DMS-level table, not fetched)
    off = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv")).set_index("DMS ID").loc[ids]
    mcols = [c for c in off.columns if c not in ["Number of Mutants", "Selection Type", "UniProt ID", "MSA_Neff_L_category", "Taxon"]]
    agg_df = meta[["coarse_selection_type", "UniProt_ID"]].copy()
    for k, (v, _) in rules.items(): agg_df[k] = v
    agg_df = pd.concat([agg_df, pd.DataFrame({"OFF " + c: pd.to_numeric(off[c], errors="coerce").to_numpy() for c in mcols}, index=agg_df.index)], axis=1)
    offagg = pd.Series({c: proteingym_agg(agg_df, "OFF " + c) for c in mcols}).sort_values(ascending=False)
    t4 = pd.DataFrame([{"rule": k, "params_billion": C[s].sum() / 1e9, "sizes": "+".join(LAB[i] for i in s), "mean_heldout": v.mean(),
                        "proteingym_style_aggregate": proteingym_agg(agg_df, k)} for k, (v, s) in rules.items()])
    t4["n_official_models_above"] = [(offagg > v).sum() for v in t4.proteingym_style_aggregate]
    assert abs(offagg["ESM2 (650M)"] - t4.proteingym_style_aggregate.iloc[0]) < 0.002, "650M aggregate != official table"
    t4.to_csv(os.path.join(R, "task4_compute.csv"), index=False)
    pw = pd.DataFrame([{"contrast": f"{x} - {y}", **{k: v for k, v in summ(rules[x][0], rules[y][0]).items() if k.startswith("diff")}}
                       for x, y in [("(e) PC1 + w*PC2", "(d) PC1 alone"), ("(e) PC1 + w*PC2", "(g) z(650M) + w*(z(15B) - z(S))"), ("(g) z(650M) + w*(z(15B) - z(S))", "(b) 15B alone"),
                                    ("(e) PC1 + w*PC2", "(b) 15B alone"), ("(d) PC1 alone", "(c) uniform average of six z-scores")]])
    pw.to_csv(os.path.join(R, "task4_pairwise.csv"), index=False); print(pw.round(4).to_string(index=False))
    offagg.rename("proteingym_style_aggregate_216").to_frame().assign(rank=np.arange(1, len(offagg) + 1)).to_csv(os.path.join(R, "task4_official_models_same_216.csv"))
    print(t4.round(4).to_string(index=False)); print(offagg.head(5).round(4).to_string(), "\nESM2 (650M) rank", list(offagg.index).index("ESM2 (650M)") + 1, "of", len(offagg))
    if not gate:
        print("gate failed: tasks 2, 3, 5 and figures skipped"); sys.exit(0)

    # ---------------- task 2: stability
    rows = []
    for k in range(5):
        (pl, ps), lm = fsize(chF[k]); sg, wg = gsize(chG[k])
        rows.append({"fold": k, "n_test": int((fold == k).sum()), "e_w": WE[chE[k]], "f_pair": f"{LAB[pl]}-{LAB[ps]}", "f_lambda": lm, "g_S": LAB[sg], "g_w": wg})
    t2 = pd.DataFrame(rows); t2.to_csv(os.path.join(R, "task2_fold_choices.csv"), index=False); print(t2.to_string(index=False))
    fg = "f" if hoF.mean() >= hoG.mean() else "g"
    curves = {"e": (WE, A_["E"], "w")}
    if fg == "f":
        pm = pd.Series([fsize(j)[0] for j in chF.values()]).mode()[0]; curves["fg"] = (WL, A_["F"][:, PAIRS.index(pm)], f"lambda, pair {LAB[pm[0]]}-{LAB[pm[1]]}")
        fch = [fsize(j)[1] for j in chF.values()]
    else:
        sm = pd.Series([gsize(j)[0] for j in chG.values()]).mode()[0]; curves["fg"] = (WE, A_["G"][:, GS.index(sm)], f"w, S = {LAB[sm]}")
        fch = [gsize(j)[1] for j in chG.values()]
    crow = []
    for key, (grid, M, lab) in curves.items():
        ho_curve = np.mean([M[fold == k].mean(0) for k in range(5)], 0)  # mean across folds of held-out-fold means
        tr_curves = np.array([M[fold != k].mean(0) for k in range(5)])
        bt = (CNT @ M) / n; lo, hi = ci(bt)
        for i, x in enumerate(grid):
            crow.append({"curve": key, "param": lab, "value": x, "heldout_mean_across_folds": ho_curve[i], "all_assay_mean": M[:, i].mean(), "lo": lo[i], "hi": hi[i],
                         **{f"train_fold{k}": tr_curves[k, i] for k in range(5)}})
    cdf = pd.DataFrame(crow); cdf.to_csv(os.path.join(R, "task2_curves.csv"), index=False)
    plat = []
    for key in ["e", "fg"]:
        c_ = cdf[cdf.curve == key]; mx = c_.heldout_mean_across_folds.max(); inn = c_[c_.heldout_mean_across_folds >= mx - 0.005]
        plat.append({"curve": key, "param": c_.param.iloc[0], "argmax": c_.value.iloc[int(c_.heldout_mean_across_folds.argmax())], "max": mx,
                     "plateau_within_0.005_from": inn.value.min(), "plateau_to": inn.value.max(), "value_at_0": c_[c_.value == 0].heldout_mean_across_folds.iloc[0]})
    plat = pd.DataFrame(plat); plat.to_csv(os.path.join(R, "task2_plateau.csv"), index=False); print(plat.round(4).to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, chosen in [(axs[0], "e", [WE[j] for j in chE.values()]), (axs[1], "fg", fch)]:
        c_ = cdf[cdf.curve == key]
        for k in range(5): ax.plot(c_.value, c_[f"train_fold{k}"], color="#52514e", lw=0.8, alpha=0.35, label="training folds (4 of 5)" if k == 0 else None)
        ax.fill_between(c_.value, c_.lo, c_.hi, color="#1c5cab", alpha=0.15, lw=0)
        ax.plot(c_.value, c_.heldout_mean_across_folds, color="#1c5cab", lw=2, label="held-out, mean across folds (band: assay bootstrap CI)")
        ax.axhline(a650.mean(), color="#52514e", ls="--", lw=1, label=f"650M alone ({a650.mean():.3f})")
        for x in chosen: ax.axvline(x, color="#eb6834", lw=1, alpha=0.6)
        ax.plot([], [], color="#eb6834", lw=1, label="value chosen in each fold")
        ax.set_xlabel(c_.param.iloc[0]); ax.set_ylabel("mean Spearman with DMS_score"); ax.grid(alpha=.25); ax.legend(fontsize=7.5, loc="lower center")
    axs[0].set_title("(e) PC1 + w·PC2"); axs[1].set_title("(f) z(L) − λ·z(S)" if fg == "f" else "(g) z(650M) + w·(z(15B) − z(S))")
    fig.tight_layout(); fig.savefig(os.path.join(P, "stability_curves.png"), dpi=150); plt.close(fig)

    # ---------------- task 3: where the best rule helps
    gain = hb - a650; t3 = []
    for nm, groups in [("Neff_L quartile", [(QLAB[q], Q == q) for q in range(4)]), ("taxon", [(x, meta.taxon.to_numpy() == x) for x in TAXA]),
                       ("coarse_selection_type", [(x, meta.coarse_selection_type.to_numpy() == x) for x in sorted(meta.coarse_selection_type.unique())]), ("all", [("all", np.ones(n, bool))])]:
        for g, m in groups:
            pt, bt = bmean(gain, m); fr, bf = bmean((gain > 0).astype(float), m)
            t3.append({"by": nm, "group": g, "n": int(m.sum()), "mean_gain": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "frac_helps": fr, "frac_lo": ci(bf)[0], "frac_hi": ci(bf)[1]})
    t3 = pd.DataFrame(t3); t3.to_csv(os.path.join(R, "task3_where_it_helps.csv"), index=False); print(t3.round(4).to_string(index=False))
    pa = pd.DataFrame({"DMS_id": ids, "fold": fold, "taxon": meta.taxon.to_numpy(), "quartile": np.array(QLAB)[Q], "selection": meta.coarse_selection_type.to_numpy(),
                       "rho_650M": a650, "rho_best": hb, "gain": gain, **{k: v for k, (v, _) in rules.items()}}).sort_values("gain")
    pa.to_csv(os.path.join(R, "per_assay_heldout.csv"), index=False); print(pa.head(10)[["DMS_id", "taxon", "rho_650M", "rho_best", "gain"]].round(4).to_string(index=False))

    # ---------------- task 5: ProGen2 transfer, ESM-2 fold choices applied without re-tuning
    p_ho = {"PC1 + w*PC2 (ESM w)": np.empty(n), "z(L) - lambda*z(S) (ESM pair, lambda)": np.empty(n), "z(base) + w*(z(xlarge) - z(S)) (ESM S, w)": np.empty(n)}
    t5c = []
    for k in range(5):
        te = fold == k; (pl, ps), lm = fsize(chF[k]); sg, wg = gsize(chG[k]); ql, qs = E2P[pl], E2P[ps]
        p_ho["PC1 + w*PC2 (ESM w)"][te] = A_["p_E"][te, chE[k]]
        p_ho["z(L) - lambda*z(S) (ESM pair, lambda)"][te] = A_["p_F"][te, PPAIRS.index((ql, qs)), list(WL).index(lm)] if ql != qs else A_["p_single"][te, ql]
        p_ho["z(base) + w*(z(xlarge) - z(S)) (ESM S, w)"][te] = A_["p_G"][te, E2P[sg], chG[k] % len(WE)] if E2P[sg] != 4 else A_["p_single"][te, 4]
        t5c.append({"fold": k, "w": WE[chE[k]], "pair": f"{PLAB[ql]}-{PLAB[qs]} (from {LAB[pl]}-{LAB[ps]})", "lambda": lm, "S": f"{PLAB[E2P[sg]]} (from {LAB[sg]})", "g_w": wg})
    pbase, pxl = A_["p_single"][:, 2], A_["p_single"][:, 4]
    t5 = []
    for k, v in {"ProGen2-base alone": pbase, "ProGen2-xlarge alone": pxl, "PC1 alone (w = 0)": A_["p_E"][:, w0], **p_ho}.items():
        o = summ(v, pbase); _, bd = bmean(v - pxl); _, bp = bmean(v - A_["p_E"][:, w0])
        t5.append({"rule": k, **o, "diff_vs_xlarge": (v - pxl).mean(), "dx_lo": ci(bd)[0], "dx_hi": ci(bd)[1],
                   "diff_vs_PC1": (v - A_["p_E"][:, w0]).mean(), "dp_lo": ci(bp)[0], "dp_hi": ci(bp)[1]})
    t5 = pd.DataFrame(t5); t5.to_csv(os.path.join(R, "task5_progen2_transfer.csv"), index=False); pd.DataFrame(t5c).to_csv(os.path.join(R, "task5_progen2_fold_recipes.csv"), index=False)
    print(t5.round(4).to_string(index=False)); print(pd.DataFrame(t5c).to_string(index=False))
    pcur = pd.DataFrame({"w": WE, "mean_spearman": A_["p_E"].mean(0)}); pcur.to_csv(os.path.join(R, "task5_progen2_w_curve_reference_only.csv"), index=False)

    # ---------------- self-check: recompute the best rule from raw scores for 5 assays end to end
    ek = best[1]
    for a_i in [0, 50, 100, 150, 215]:
        Xe, _, y = jobs[a_i]; Z, T, _ = pca_scores(Xe); k = fold[a_i]
        if ek == "e": s = T[:, 0] + WE[chE[k]] * T[:, 1]
        elif ek == "f": (pl, ps), lm = fsize(chF[k]); s = Z[:, pl] - lm * Z[:, ps]
        elif ek == "g": sg, wg = gsize(chG[k]); s = Z[:, 3] + wg * (Z[:, 5] - Z[:, sg])
        elif ek == "c": s = Z.mean(1)
        elif ek == "d": s = T[:, 0]
        else: s = Z[:, 5]
        assert abs(np.corrcoef(rankdata(s), rankdata(y))[0, 1] - hb[a_i]) < 1e-9, a_i
    print("self-check: best rule recomputed from raw scores for 5 assays OK")

    # ---------------- figure
    fig, ax = plt.subplots(figsize=(6.4, 6))
    lims = [min(a650.min(), hb.min()) - 0.03, max(a650.max(), hb.max()) + 0.03]
    ax.plot(lims, lims, color="#52514e", lw=1, alpha=0.7, label="y = x")
    tx = meta.taxon.to_numpy()
    for x, c, mk in zip(TAXA, TCOL, TMK):
        m = tx == x; ax.scatter(a650[m], hb[m], s=30, color=c, marker=mk, edgecolor="#ffffff", lw=0.6, label=f"{x} ({m.sum()})", zorder=3)
    r_ = t3[t3.group == "all"].iloc[0]
    ax.text(0.03, 0.97, f"mean gain {r_.mean_gain:+.3f} [{r_.lo:+.3f}, {r_.hi:+.3f}]\nhelps in {r_.frac_helps:.0%} of {n} assays", transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="#ffffff", edgecolor="#52514e", lw=0.6, alpha=0.9))
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
    ax.set_xlabel("Spearman, ESM-2 650M alone"); ax.set_ylabel(f"Spearman, held-out {best.split(' ')[0]} rule"); ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"Best held-out rule vs 650M: {best}", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(P, "contrast_gain.png"), dpi=150); plt.close(fig)
    print("done")

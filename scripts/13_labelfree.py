"""Brief: label-free per-protein ensemble weighting over all ProteinGym zero-shot models.

Pass 1 (label-free): inventory of every model column in raw/zero_shot_substitutions_scores.zip per assay, and score orientation:
  per assay, corr(model z-score, mean z-score of all other models); a model is flipped if that corr is negative in most assays.
Pass 2: per assay (one file at a time, never all assays in memory), z-score every model, orient, and build:
  (b) plain average; (c) spectral weights = leading eigenvector of the correlation matrix with its diagonal replaced by the
  rank-one fit (iterated: diag <- lambda*v^2), rho_hat = sqrt(lambda)*v, weights = rho_hat, global sign so weights sum > 0;
  (d) family-aware: average z-scores within each family, re-standardise, apply (c) across the family representatives
  (Jaffe et al. 2016 style: within-family dependence removed by collapsing each family to one predictor);
  (f) top-k of (c) (k models with largest rho_hat, weights rho_hat renormalised) and of (d) (k families);
  (e) oracle: in-sample least squares of rank(DMS) on all z-scores [uses labels, upper bound only].
Labels are used ONLY for: per-assay Spearman (evaluation), choosing (a) and k on training folds, the oracle (e), and the task-3
residual diagnosis. Bootstrap: 2,000 assay resamples, seed 0, v2 folds held fixed.
Usage: python -I 13_labelfree.py <proteingym_dir> [B=2000]
Writes only into results/labelfree/ and plots/labelfree/.
"""
import sys, os, zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "proteingym")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
ZIP = os.path.join(root, "raw", "zero_shot_substitutions_scores.zip")
NONMODEL = {"mutant", "mutated_sequence", "DMS_score", "DMS_score_bin", "DMS_bin_score"}
FAMILIES = {
    "MSA alignment-based": ["Site_Independent", "EVmutation", "DeepSequence_single", "DeepSequence_ensemble", "EVE_single", "EVE_ensemble", "GEMME", "SiteRM"],
    "MSA Transformer": ["MSA_Transformer_single", "MSA_Transformer_ensemble"], "PoET": ["PoET"],
    "Tranception/TranceptEVE": ["Tranception_S_no_retrieval", "Tranception_M_no_retrieval", "Tranception_L_no_retrieval", "Tranception_S", "Tranception_M", "Tranception_L",
                                "TranceptEVE_S", "TranceptEVE_M", "TranceptEVE_L"],
    "ESM-1": ["ESM1b", "ESM1v_single", "ESM1v_ensemble"], "ESM-2": ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"],
    "ESM3/ESM-C": ["ESM3", "ESMC-300M", "ESMC-600M"], "ProGen2": ["Progen2_small", "Progen2_medium", "Progen2_base", "Progen2_large", "Progen2_xlarge"],
    "ProGen3": ["Progen3_112m", "Progen3_219m", "Progen3_339m", "Progen3_762m", "Progen3_1b", "Progen3_3b"], "RITA": ["RITA_s", "RITA_m", "RITA_l", "RITA_xl"],
    "xTrimoPGLM": ["xTrimoPGLM-1B-MLM", "xTrimoPGLM-3B-MLM", "xTrimoPGLM-10B-MLM", "xTrimoPGLM-1B-CLM", "xTrimoPGLM-3B-CLM", "xTrimoPGLM-7B-CLM", "xTrimoPGLM-100B-int4"],
    "CARP": ["CARP_600K", "CARP_38M", "CARP_76M", "CARP_640M"], "UniRep": ["Unirep", "Unirep_evotune"], "Wavenet": ["Wavenet"], "ProtGPT2": ["ProtGPT2"],
    "VESPA": ["VESPA", "VESPAl", "VespaG"], "Inverse folding (ESM-IF1, ProteinMPNN, MIF)": ["ESM-IF1", "ProteinMPNN", "MIF", "MIFST"],
    "ProtSSN": ["ProtSSN_k10_h512", "ProtSSN_k10_h768", "ProtSSN_k10_h1280", "ProtSSN_k20_h512", "ProtSSN_k20_h768", "ProtSSN_k20_h1280", "ProtSSN_k30_h512",
                "ProtSSN_k30_h768", "ProtSSN_k30_h1280", "ProtSSN_ensemble"],
    "SaProt": ["SaProt_35M_AF2", "SaProt_650M_AF2"], "ProSST": ["ProSST-20", "ProSST-128", "ProSST-512", "ProSST-1024", "ProSST-2048", "ProSST-4096"],
    "S2F/S3F": ["S2F", "S2F_MSA", "S3F", "S3F_MSA"], "MULAN": ["MULAN_small"], "VenusREM": ["VenusREM"], "ESCOTT": ["ESCOTT"], "RSALOR": ["RSALOR"]}
# colour groups for the figure only (4 validated categorical hues)
CGROUP = {"MSA-based": ["MSA alignment-based", "MSA Transformer", "PoET", "Tranception/TranceptEVE"], "ESM (1/2/3/C)": ["ESM-1", "ESM-2", "ESM3/ESM-C"],
          "other sequence-only PLMs": ["ProGen2", "ProGen3", "RITA", "xTrimoPGLM", "CARP", "UniRep", "Wavenet", "ProtGPT2", "VESPA"],
          "structure-based": ["Inverse folding (ESM-IF1, ProteinMPNN, MIF)", "ProtSSN", "SaProt", "ProSST", "S2F/S3F", "MULAN", "VenusREM", "ESCOTT", "RSALOR"]}
CCOL = {"MSA-based": "#2a78d6", "ESM (1/2/3/C)": "#eb6834", "other sequence-only PLMs": "#1baf7a", "structure-based": "#eda100"}
KS = [3, 5, 10, 20]
QLAB = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
TAXA = ["Human", "Eukaryote", "Prokaryote", "Virus"]
WORKERS = min(8, os.cpu_count() or 1)
R = os.path.join(root, "results", "labelfree"); P = os.path.join(root, "plots", "labelfree")


def ci(v, axis=0): return tuple(np.nanpercentile(v, [2.5, 97.5], axis=axis))


def rcorr(a, b):
    """Pearson between columns of a (m,p) and vector b (m,) -> (p,)"""
    a = a - a.mean(0); b = b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum())


def zscore(X):
    sd = X.std(0); return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0), sd > 0


def spectral(Rm, iters=500, tol=1e-10):
    """rank-one fit to the off-diagonal of a correlation matrix: returns rho_hat (sign: sum > 0)"""
    A = Rm.copy(); off = Rm - np.diag(np.diag(Rm)); d = np.abs(off).max(1)
    for _ in range(iters):
        np.fill_diagonal(A, d); lam, V = np.linalg.eigh(A); v = V[:, -1]; dn = np.clip(lam[-1] * v ** 2, 0, 1)
        if np.abs(dn - d).max() < tol: d = dn; break
        d = dn
    np.fill_diagonal(A, d); lam, V = np.linalg.eigh(A); rho = np.sqrt(max(lam[-1], 0)) * V[:, -1]
    return rho if rho.sum() >= 0 else -rho


def read_assay(name, cols):
    return pd.read_csv(zipfile.ZipFile(ZIP).open(name + ".csv"), usecols=lambda c: c in set(cols) | {"DMS_score"})


def pass1(name):
    d = pd.read_csv(zipfile.ZipFile(ZIP).open(name + ".csv"))
    mc = [c for c in d.columns if c not in NONMODEL]
    nn = d[mc].notna().sum(); X = d[mc].to_numpy(float)
    full = nn.to_numpy() == len(d)
    Z, ok = zscore(np.where(np.isnan(X), np.nanmean(X, 0), X))
    loo = (Z.sum(1, keepdims=True) - Z) / (Z.shape[1] - 1)          # mean of all other models (label-free)
    c = np.array([np.corrcoef(Z[:, j], loo[:, j])[0, 1] if ok[j] else np.nan for j in range(len(mc))])
    return name, len(d), dict(zip(mc, nn.to_numpy())), dict(zip(mc, c)), dict(zip(mc, ok))


def pass2(args):
    name, models, sign, fam_idx = args
    d = read_assay(name, models); y = d.DMS_score.to_numpy(float); X = d[models].to_numpy(float) * sign[None, :]
    Z, _ = zscore(X); ry = rankdata(y); m = len(models)
    Rk = rankdata(Z, axis=0); single = rcorr(Rk, ry)
    Rm = np.corrcoef(Z.T); rho = spectral(Rm)
    F = np.column_stack([Z[:, ix].mean(1) for ix in fam_idx]); Fz, _ = zscore(F); rho_f = spectral(np.corrcoef(Fz.T))
    cols = {"b": Z.mean(1), "c": Z @ rho, "d": Fz @ rho_f}
    order = np.argsort(-rho, kind="stable"); order_f = np.argsort(-rho_f, kind="stable"); nf = {}
    for k in KS:
        w = np.zeros(m); w[order[:k]] = rho[order[:k]]; cols[f"c_top{k}"] = Z @ w
        sel = order_f[:min(k, len(fam_idx))]; wf = np.zeros(len(fam_idx)); wf[sel] = rho_f[sel]; cols[f"d_top{k}"] = Fz @ wf
        nf[k] = int(sum(len(fam_idx[i]) for i in sel))
    ys = (ry - ry.mean()) / ry.std(); beta = np.linalg.lstsq(Z, ys, rcond=None)[0]; cols["e_oracle"] = Z @ beta  # USES LABELS (upper bound)
    keys = list(cols); r = rcorr(rankdata(np.column_stack([cols[k] for k in keys]), axis=0), ry)
    # task 3 diagnosis (USES LABELS): partial Spearman between models given DMS = correlation of rank residuals
    Cm = np.corrcoef(np.column_stack([Rk, ry]).T); ryv = Cm[:-1, -1]
    Pm = (Cm[:-1, :-1] - np.outer(ryv, ryv)) / np.sqrt(np.outer(1 - ryv ** 2, 1 - ryv ** 2))
    return {"single": single, "rho": rho, "rho_f": rho_f, "rules": dict(zip(keys, r)), "n_models_dtop": nf, "res_corr": Pm, "raw_corr": Rm, "n": len(y)}


def proteingym_agg(df, m):
    """Official ProteinGym aggregation (copied from 02)"""
    a = df.groupby(["coarse_selection_type", "UniProt_ID"])[m].mean()
    return a.groupby(level=0).mean().mean()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)

    t = pd.read_csv(os.path.join(root, "results", "per_assay_per_model_spearman.csv"))
    W11 = t.pivot(index="DMS_id", columns="model", values="spearman")
    meta = t.drop_duplicates("DMS_id").set_index("DMS_id").loc[W11.index, ["MSA_Neff_L", "Neff_L_quartile", "taxon", "coarse_selection_type", "UniProt_ID"]]
    meta = meta[meta.MSA_Neff_L > 0]; ids = meta.index.to_numpy(); n = len(ids)
    Q = meta.Neff_L_quartile.map({q: i for i, q in enumerate(QLAB)}).to_numpy(int)
    fold = pd.read_csv(os.path.join(root, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    assert n == 216 and sorted(set(fold)) == [0, 1, 2, 3, 4]

    # ---------------- pass 1: inventory + label-free orientation
    with Pool(WORKERS) as pool: P1 = pool.map(pass1, list(ids), chunksize=1)
    nvar = pd.Series({a: nv for a, nv, *_ in P1}); NN = pd.DataFrame({a: c for a, _, c, _, _ in P1}).T.loc[ids]
    CO = pd.DataFrame({a: c for a, _, _, c, _ in P1}).T.loc[ids]; OK = pd.DataFrame({a: c for a, *_, c in P1}).T.loc[ids]
    allm = list(NN.columns); fr = NN.div(nvar[ids], axis=0)
    inv = pd.DataFrame({"model": allm, "family": [next((f for f, ms in FAMILIES.items() if m in ms), "UNASSIGNED") for m in allm],
                        "assays_full": [(fr[m] == 1).sum() for m in allm], "assays_partial": [((fr[m] > 0) & (fr[m] < 1)).sum() for m in allm],
                        "assays_missing": [(fr[m].isna() | (fr[m] == 0)).sum() for m in allm], "assays_constant": [(~OK[m].astype(bool)).sum() for m in allm],
                        "median_corr_with_others": [CO[m].median() for m in allm], "frac_assays_neg_corr_with_others": [(CO[m] < 0).mean() for m in allm]})
    inv["flipped"] = inv.frac_assays_neg_corr_with_others > 0.5
    models = inv.loc[(inv.assays_full == n) & (inv.assays_constant == 0), "model"].tolist()
    assert set(models) == set(sum(FAMILIES.values(), [])), ("family table mismatch", set(models) ^ set(sum(FAMILIES.values(), [])))
    models = sum(FAMILIES.values(), [])  # family order
    inv["used"] = inv.model.isin(models); inv.to_csv(os.path.join(R, "inventory.csv"), index=False)
    print(inv.sort_values("median_corr_with_others").to_string(index=False)); print("models used:", len(models), " flipped:", inv[inv.flipped].model.tolist(), flush=True)
    sign = np.where(inv.set_index("model").loc[models, "flipped"], -1.0, 1.0)
    fams = list(FAMILIES); fam_idx = [np.array([models.index(m) for m in FAMILIES[f]]) for f in fams]; fam_of = np.array([next(i for i, f in enumerate(fams) if m in FAMILIES[f]) for m in models])
    M = len(models)

    # ---------------- pass 2: per-assay rules
    with Pool(WORKERS) as pool: S = pool.map(pass2, [(a, models, sign, fam_idx) for a in ids], chunksize=1)
    SP = np.array([s["single"] for s in S]); RHO = np.array([s["rho"] for s in S]); RHOF = np.array([s["rho_f"] for s in S])
    RU = pd.DataFrame([s["rules"] for s in S]); NFD = pd.DataFrame([s["n_models_dtop"] for s in S])
    d11 = max(np.abs(SP[:, models.index(m11)] - W11.loc[ids, m11].to_numpy()).max() for m11 in W11.columns)  # subset .gz stores rounded scores -> a few ties differ
    print("max |Spearman - per_assay csv| over the 11 project models:", d11); assert d11 < 2e-3  # SCOUT cross-check of the subset vs official: max 0.0017
    assert not np.isnan(SP).any() and not RU.isna().any().any()
    print("variants:", sum(s["n"] for s in S), flush=True)
    pd.DataFrame(SP, index=ids, columns=models).to_csv(os.path.join(R, "per_assay_model_spearman.csv"))
    pd.DataFrame(RHO, index=ids, columns=models).to_csv(os.path.join(R, "per_assay_rho_hat.csv"))

    # ---------------- bootstrap + CV machinery
    boot_idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    CNT = np.array([np.bincount(b, minlength=n) for b in boot_idx]).astype(float)
    def bmean(x, mask=None):
        m_ = np.ones(n, bool) if mask is None else mask; w = CNT * m_[None, :]; return x[m_].mean(), (w @ x) / w.sum(1)
    def dci(x, y, mask=None): pt, bt = bmean(x - y, mask); return pt, ci(bt)[0], ci(bt)[1]
    def cv(grid):
        ho = np.empty(n); ch = {}
        for k in range(5):
            tr, te = fold != k, fold == k; j = int(np.argmax(grid[tr].mean(0))); ch[k] = j; ho[te] = grid[te, j]  # train-only choice
        return ho, ch
    hoA, chA = cv(SP)
    hoCk, chCk = cv(RU[[f"c_top{k}" for k in KS]].to_numpy()); hoDk, chDk = cv(RU[[f"d_top{k}" for k in KS]].to_numpy())
    nDk = np.array([NFD.iloc[i, chDk[fold[i]]] for i in range(n)], float)
    rules = {"(a) best single model (chosen on training folds)": (hoA, np.ones(n)), "(b) plain average of all models": (RU.b.to_numpy(), np.full(n, M)),
             "(c) spectral weights (label-free)": (RU.c.to_numpy(), np.full(n, M)), "(d) family-aware spectral (label-free)": (RU.d.to_numpy(), np.full(n, M)),
             "(f) top-k of (c), k on training folds": (hoCk, np.array([KS[chCk[f]] for f in fold], float)), "(f) top-k families of (d), k on training folds": (hoDk, nDk),
             "(e) oracle weights [USES LABELS, upper bound]": (RU.e_oracle.to_numpy(), np.full(n, M))}
    fch = pd.DataFrame([{"fold": k, "a_model": models[chA[k]], "c_top_k": KS[chCk[k]], "d_top_k_families": KS[chDk[k]]} for k in range(5)])
    fch.to_csv(os.path.join(R, "task1_fold_choices.csv"), index=False); print(fch.to_string(index=False))

    # ---------------- task 0 gate
    g = dci(RU.c.to_numpy(), RU.b.to_numpy()); gate = g[1] > 0 or g[2] < 0
    pd.DataFrame([{"comparison": "(c) spectral - (b) plain average", "diff": g[0], "lo": g[1], "hi": g[2], "CI_excludes_zero": gate}]).to_csv(os.path.join(R, "task0_gate.csv"), index=False)
    print("GATE (c)-(b):", g, "CI excludes 0" if gate else "CI INCLUDES 0", flush=True)

    # ---------------- task 1/4 held-out table
    hoB = RU.b.to_numpy()
    def rule_row(k, ho, nm):
        pt, bt = bmean(ho); vb, va = dci(ho, hoB), dci(ho, hoA)
        return {"rule": k, "mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "vs_b": vb[0], "vs_b_lo": vb[1], "vs_b_hi": vb[2], "vs_a": va[0], "vs_a_lo": va[1], "vs_a_hi": va[2], "n_models_mean": nm.mean()}
    t1 = pd.DataFrame([rule_row(k, ho, nm) for k, (ho, nm) in rules.items()])
    for k in KS:  # fixed-k reference rows (not tuned)
        t1 = pd.concat([t1, pd.DataFrame([rule_row(f"  reference: top-{k} of (c), fixed k", RU[f"c_top{k}"].to_numpy(), np.full(n, k)),
                                          rule_row(f"  reference: top-{k} families of (d), fixed k", RU[f"d_top{k}"].to_numpy(), NFD[k].to_numpy(float))])])
    t1.to_csv(os.path.join(R, "task1_4_heldout.csv"), index=False); print(t1.round(4).to_string(index=False), flush=True)

    # ---------------- task 2: does agreement reveal accuracy? (label-free rho_hat vs actual Spearman)
    pr = np.array([np.corrcoef(RHO[i], SP[i])[0, 1] for i in range(n)]); sr = np.array([np.corrcoef(rankdata(RHO[i]), rankdata(SP[i]))[0, 1] for i in range(n)])
    top5 = np.argsort(-SP, 1)[:, :5]; s5 = np.array([np.corrcoef(rankdata(RHO[i, top5[i]]), rankdata(SP[i, top5[i]]))[0, 1] for i in range(n)])
    best_hit = (RHO.argmax(1) == SP.argmax(1)).astype(float); in_top5 = np.array([RHO[i].argmax() in top5[i] for i in range(n)], float)
    sp_est_best = SP[np.arange(n), RHO.argmax(1)]; sp_rand = SP.mean(1); sp_best = SP.max(1)
    t2 = []
    for nm, x, base in [("Pearson(rho_hat, actual) per assay, mean", pr, None), ("Spearman(rho_hat, actual) per assay, mean", sr, None),
                        ("Spearman within the actual top-5 models, mean", s5, None), ("estimated best = actual best (hit rate)", best_hit, 1 / M),
                        ("estimated best is in actual top 5", in_top5, 5 / M), ("actual Spearman of estimated-best model", sp_est_best, None),
                        ("actual Spearman of a random model (mean over models)", sp_rand, None), ("actual Spearman of the actual best model", sp_best, None)]:
        pt, bt = bmean(x); t2.append({"quantity": nm, "estimate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "random_baseline": base})
    d_ = dci(sp_est_best, sp_rand); t2.append({"quantity": "estimated-best minus random model", "estimate": d_[0], "lo": d_[1], "hi": d_[2]})
    d_ = dci(sp_est_best, hoA); t2.append({"quantity": "estimated-best (per assay) minus (a) best single on training folds", "estimate": d_[0], "lo": d_[1], "hi": d_[2]})
    pooled = np.corrcoef(RHO.ravel(), SP.ravel())[0, 1]; t2.append({"quantity": "pooled Pearson over all (assay, model) points", "estimate": pooled})
    t2 = pd.DataFrame(t2); t2.to_csv(os.path.join(R, "task2_rho_recovery.csv"), index=False); print(t2.round(4).to_string(index=False), flush=True)
    pd.DataFrame({"model": models, "family": [fams[i] for i in fam_of], "mean_rho_hat": RHO.mean(0), "mean_actual_spearman": SP.mean(0),
                  "corr_rho_hat_actual_across_assays": [np.corrcoef(RHO[:, j], SP[:, j])[0, 1] for j in range(M)]}).to_csv(os.path.join(R, "task2_per_model.csv"), index=False)

    # figure 1 (task 2)
    cg_of = {f: g for g, fs in CGROUP.items() for f in fs}; assert set(cg_of) == set(fams)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for gname, col in CCOL.items():
        mk = np.array([cg_of[fams[i]] == gname for i in fam_of]); ax.scatter(RHO[:, mk].ravel(), SP[:, mk].ravel(), s=3, color=col, alpha=0.25, lw=0, rasterized=True)
        ax.scatter([], [], s=25, color=col, label=f"{gname} ({mk.sum()} models)")
    lim = [min(RHO.min(), SP.min()) - 0.02, max(RHO.max(), SP.max()) + 0.02]; ax.plot(lim, lim, color="#52514e", lw=1, label="y = x")
    r2_ = t2.set_index("quantity").estimate
    ax.text(0.03, 0.97, f"pooled Pearson {pooled:.2f}\nper-assay Pearson, mean {r2_.iloc[0]:.2f} [{t2.lo.iloc[0]:.2f}, {t2.hi.iloc[0]:.2f}]\nper-assay Spearman, mean {r2_.iloc[1]:.2f} [{t2.lo.iloc[1]:.2f}, {t2.hi.iloc[1]:.2f}]",
            transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(facecolor="#ffffff", edgecolor="#52514e", lw=0.6, alpha=0.95))
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); ax.grid(alpha=.25)
    ax.set_xlabel("estimated ρ (label-free, leading eigenvector)"); ax.set_ylabel("actual Spearman with DMS_score")
    ax.legend(fontsize=7.5, loc="lower right", markerscale=1); ax.set_title(f"Label-free accuracy estimate vs actual, {n} assays × {M} models", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(P, "rho_estimated_vs_actual.png"), dpi=150); plt.close(fig)

    if not gate:  # brief: CI includes zero -> finish tasks 1, 2 and 6 only
        pd.DataFrame([{"rule": k, "models_run_per_protein_mean": nm.mean()} for k, (ho, nm) in rules.items()]).to_csv(os.path.join(R, "task6_cost.csv"), index=False)
        print("gate: CI includes 0 -> tasks 3, 4, 5 and the pareto figure skipped"); sys.exit(0)

    # ---------------- task 3: dependence diagnosis [USES LABELS]
    PM = np.array([s["res_corr"] for s in S]); same = fam_of[:, None] == fam_of[None, :]; offd = ~np.eye(M, dtype=bool)
    within = np.array([PM[i][same & offd].mean() for i in range(n)]); cross = np.array([PM[i][~same].mean() for i in range(n)]); allm_ = np.array([PM[i][offd].mean() for i in range(n)])
    gc, gd = RU.c.to_numpy() - hoB, RU.d.to_numpy() - hoB
    sp_ = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    t3 = []
    for nm, x in [("mean within-family residual corr", within), ("mean cross-family residual corr", cross), ("within minus cross", within - cross), ("mean residual corr, all pairs", allm_)]:
        pt, bt = bmean(x); t3.append({"quantity": nm, "estimate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1]})
    for nm, (a_, b_) in [("Spearman(mean residual corr, gain c-b)", (allm_, gc)), ("Spearman(mean residual corr, gain d-b)", (allm_, gd)),
                         ("Spearman(cross-family residual corr, gain d-b)", (cross, gd)), ("Spearman(mean residual corr, d-c)", (allm_, gd - gc))]:
        bt = np.array([sp_(a_[b], b_[b]) for b in boot_idx]); t3.append({"quantity": nm, "estimate": sp_(a_, b_), "lo": ci(bt)[0], "hi": ci(bt)[1]})
    hi_dep = allm_ >= np.median(allm_); fail = gc < 0
    for nm, mk in [("high-dependence half", hi_dep), ("low-dependence half", ~hi_dep), ("assays where (c) loses to (b)", fail)]:
        for lab, x in [("gain c-b", gc), ("gain d-b", gd)]:
            pt, bt = bmean(x, mk); t3.append({"quantity": f"{lab}, {nm} (n={int(mk.sum())})", "estimate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1]})
    t3 = pd.DataFrame(t3); t3.to_csv(os.path.join(R, "task3_dependence.csv"), index=False); print(t3.round(4).to_string(index=False), flush=True)
    fam_rc = pd.DataFrame([{"family": f, "n_models": len(ix), "mean_within_residual_corr": np.mean([PM[i][np.ix_(ix, ix)][~np.eye(len(ix), dtype=bool)].mean() for i in range(n)]) if len(ix) > 1 else np.nan}
                           for f, ix in zip(fams, fam_idx)]); fam_rc.to_csv(os.path.join(R, "task3_within_family_by_family.csv"), index=False)

    # ---------------- task 4: breakdowns (held-out)
    t4 = []
    for by, groups in [("Neff_L quartile", [(QLAB[q], Q == q) for q in range(4)]), ("taxon", [(x, meta.taxon.to_numpy() == x) for x in TAXA])]:
        for gname, mk in groups:
            for k, (ho, _) in rules.items():
                pt, bt = bmean(ho, mk); vb = dci(ho, hoB, mk)
                t4.append({"by": by, "group": gname, "n": int(mk.sum()), "rule": k, "mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "vs_b": vb[0], "vs_b_lo": vb[1], "vs_b_hi": vb[2]})
    t4 = pd.DataFrame(t4); t4.to_csv(os.path.join(R, "task4_by_quartile_taxon.csv"), index=False)

    # ---------------- task 5: project blends + official table (local raw file, not fetched)
    gt = pd.read_csv(os.path.join(root, "results", "gated", "per_assay_heldout.csv")).set_index("DMS_id").loc[ids]
    comp = dict(rules); comp["project: 650M + w*ProGen2-xlarge (results/gated)"] = (gt["T3 650M + ProGen2 M"].to_numpy(), np.full(n, 2))
    comp["project: 650M + 15B + ProGen2-xlarge (results/gated)"] = (gt["T3 650M + 15B + ProGen2 M"].to_numpy(), np.full(n, 3))
    off = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv")).set_index("DMS ID").loc[ids]
    ocols = [c for c in off.columns if c not in ["Number of Mutants", "Selection Type", "UniProt ID", "MSA_Neff_L_category", "Taxon"]]
    O = off[ocols].apply(pd.to_numeric, errors="coerce")
    agg_df = pd.concat([meta[["coarse_selection_type", "UniProt_ID"]], O.add_prefix("OFF ")], axis=1)
    offagg = pd.Series({c: proteingym_agg(agg_df, "OFF " + c) for c in ocols}); offmean = O.mean()
    top = offagg.idxmax(); comp[f"official best single model: {top}"] = (O[top].to_numpy(), np.full(n, 1))
    t5 = []
    for k, (ho, nm) in comp.items():
        agg_df["_r"] = ho; a_ = proteingym_agg(agg_df, "_r"); pt, bt = bmean(ho); vb = dci(ho, hoB)
        t5.append({"rule": k, "mean": pt, "lo": ci(bt)[0], "hi": ci(bt)[1], "vs_b": vb[0], "vs_b_lo": vb[1], "vs_b_hi": vb[2], "proteingym_aggregate": a_,
                   "official_models_above_agg": int((offagg > a_ + 1e-12).sum()), "official_models_above_mean": int((offmean > pt + 1e-12).sum()), "n_official_models": len(ocols), "n_models_mean": nm.mean()})
    t5 = pd.DataFrame(t5); t5.to_csv(os.path.join(R, "task5_comparison.csv"), index=False); print(t5.round(4).to_string(index=False), flush=True)

    # ---------------- task 6: cost
    t6 = pd.DataFrame([{"rule": k, "models_run_per_protein_mean": nm.mean(), "models_run_min": nm.min(), "models_run_max": nm.max()} for k, (ho, nm) in comp.items()])
    t6.to_csv(os.path.join(R, "task6_cost.csv"), index=False); print(t6.to_string(index=False))
    pd.DataFrame({"DMS_id": ids, "fold": fold, "quartile": np.array(QLAB)[Q], "taxon": meta.taxon.to_numpy(), "mean_residual_corr": allm_, "within_family_residual_corr": within,
                  "cross_family_residual_corr": cross, **{k: v[0] for k, v in comp.items()}}).to_csv(os.path.join(R, "per_assay_heldout.csv"), index=False)

    # ---------------- self-check: rebuild (c) for 3 assays from raw scores, with an independent power iteration
    for a_i in [0, 107, 215]:
        d = read_assay(ids[a_i], models); X = d[models].to_numpy(float) * sign; Z = (X - X.mean(0)) / X.std(0); Rm = np.corrcoef(Z.T)
        v = np.ones(M) / np.sqrt(M); dg = np.abs(Rm - np.diag(np.diag(Rm))).max(1)
        for _ in range(3000):
            A = Rm.copy(); np.fill_diagonal(A, dg)
            for _ in range(50): v = A @ v; v /= np.linalg.norm(v)
            lam = v @ A @ v; dg = np.clip(lam * v ** 2, 0, 1)
        rho_chk = np.sqrt(lam) * v * np.sign(v.sum())
        assert np.abs(rho_chk - RHO[a_i]).max() < 1e-4, (a_i, np.abs(rho_chk - RHO[a_i]).max())
        r_chk = np.corrcoef(rankdata(Z @ RHO[a_i]), rankdata(d.DMS_score))[0, 1]; assert abs(r_chk - RU.c.iloc[a_i]) < 1e-9
    print("self-check: spectral weights rebuilt by power iteration for 3 assays OK", flush=True)

    # ---------------- figure 2
    pp = t5[~t5.rule.str.startswith("official")].copy(); elig = ~pp.rule.str.contains("USES LABELS")
    pp["frontier"] = [bool(e) and not ((pp.n_models_mean[elig] <= r_.n_models_mean) & (pp["mean"][elig] > r_["mean"])).any() for e, (_, r_) in zip(elig, pp.iterrows())]
    pp.to_csv(os.path.join(R, "pareto_points.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8.6, 6.0)); fr_ = pp[pp.frontier].sort_values("n_models_mean")
    YTOP = 0.60; LOFF = {"(b)": (9, -6, "left"), "(c)": (9, 2, "left"), "(d)": (9, 10, "left"), "(f)": (-8, 8, "right")}  # (f) both top-k rules: label left
    ax.plot(fr_.n_models_mean, fr_["mean"], "-", color="#1c5cab", lw=1.5, alpha=0.7, label="frontier (label-free rules)")
    key = []
    for i, (_, r_) in enumerate(pp.sort_values(["n_models_mean", "mean"]).iterrows(), 1):
        orc = "USES LABELS" in r_.rule; col = "#1c5cab" if r_.frontier else "#52514e"
        if orc:  # off scale: drawn as a marker at the top edge so the label-free rules stay readable
            ax.annotate(f"{i} (off scale, {r_['mean']:.3f})", (r_.n_models_mean, YTOP), xytext=(0, -12), textcoords="offset points", fontsize=8, ha="right", va="top", color="#2b2b2b",
                        arrowprops=dict(arrowstyle="->", color="#52514e", lw=1))
        else:
            ax.errorbar(r_.n_models_mean, r_["mean"], yerr=[[r_["mean"] - r_.lo], [r_.hi - r_["mean"]]], fmt="o", ms=8, capsize=3, color=col, mec=col, mew=1.5)
            dx, dy, ha = LOFF.get(r_.rule[:3], (7, 7, "left"))
            ax.annotate(str(i), (r_.n_models_mean, r_["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#2b2b2b", ha=ha, va="center")
        key.append(f"{i}  {r_.rule}  ({r_.n_models_mean:.1f} models, {r_['mean']:.3f})")
    ax.text(0.02, 0.98, chr(10).join(key), transform=ax.transAxes, va="top", ha="left", fontsize=7, color="#2b2b2b", bbox=dict(facecolor="#ffffff", edgecolor="#52514e", lw=0.6, alpha=0.95))
    ax.plot([], [], "o", color="#1c5cab", label="on frontier"); ax.plot([], [], "o", color="#52514e", label="off frontier"); ax.plot([], [], "o", mfc="#ffffff", mec="#52514e", label="oracle (uses labels)")
    ax.set_xscale("log"); ax.set_xlabel("models run per protein (mean, log scale)"); ax.set_ylabel("mean held-out Spearman (95% CI)")
    ax.set_ylim(0.43, YTOP); ax.grid(alpha=.25, which="both"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Accuracy vs number of models, held-out over 216 assays", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(P, "labelfree_pareto.png"), dpi=150); plt.close(fig)
    print("done")

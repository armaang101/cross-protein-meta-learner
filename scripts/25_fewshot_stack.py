"""Few-shot stacking with a spectral prior (IMLO_FEWSHOT_STACK_BRIEF). Choices are frozen at the top of FEWSHOT_REPORT.md.
Usage: py -3.13 -I 25_fewshot_stack.py <proteingym_dir> [workers=2]
Imports read_assay / zscore / spectral / FAMILIES from scripts/13_labelfree.py read-only (main block guarded).
Writes results/fewshot/ and plots/fewshot/ only.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # 1 BLAS thread per worker, 2 workers -> at most 2 cores
sys.dont_write_bytecode = True
import re, importlib.util
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
from scipy import sparse
from multiprocessing import Pool

ROOT = sys.argv[1]; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
sys.argv = [sys.argv[0], ROOT]  # script 13 reads root from argv at import
_sp = importlib.util.spec_from_file_location("labelfree13", os.path.join(ROOT, "scripts", "13_labelfree.py"))
lf = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(lf)

KS = [8, 16, 24, 48, 96]; R = 20; B = 2000
LAMS = 10.0 ** np.arange(-1, 5.01, 0.5)          # 13 values
NL = len(LAMS)
MODELS = sum(lf.FAMILIES.values(), [])
FAMS = list(lf.FAMILIES)
FAM_IDX = [np.array([MODELS.index(m) for m in lf.FAMILIES[f]]) for f in FAMS]
VEN = MODELS.index("VenusREM")
# column layout of the per-draw result matrix
COLS = (["B0", "B1"] + [f"B2_{i}" for i in range(NL)] + [f"B3_{i}" for i in range(NL)]
        + [f"M1c_{i}" for i in range(NL)] + ["M1c_inf"] + [f"M1d_{i}" for i in range(NL)] + ["M1d_inf"] + ["s0c"])
BLOCK = {"B2": [f"B2_{i}" for i in range(NL)], "B3": [f"B3_{i}" for i in range(NL)],
         "M1c": [f"M1c_{i}" for i in range(NL)] + ["M1c_inf"], "M1d": [f"M1d_{i}" for i in range(NL)] + ["M1d_inf"]}
LAMLAB = {m: [f"{l:g}" for l in LAMS] + (["inf"] if m.startswith("M1") else []) for m in BLOCK}
CI_ = {c: i for i, c in enumerate(COLS)}
MUT = re.compile(r"([A-Z])(\d+)([A-Z])")


def blom(v):
    r = rankdata(v); return norm.ppf((r - 0.375) / (len(v) + 0.25))


def spearman_cols(P, y):
    """Spearman of each column of P with y (average ranks)."""
    Rp = rankdata(P, axis=0); ry = rankdata(y)
    Rp = Rp - Rp.mean(0); ry = ry - ry.mean()
    return (Rp * ry[:, None]).sum(0) / np.sqrt((Rp ** 2).sum(0) * (ry ** 2).sum())


def load(name):
    d = lf.read_assay(name, MODELS + ["mutant"])
    X = d[MODELS].to_numpy(float); Z, ok = lf.zscore(X); assert ok.all()
    y = d.DMS_score.to_numpy(float)
    w0 = lf.spectral(np.corrcoef(Z.T)); s0c = Z @ w0
    F = np.column_stack([Z[:, ix].mean(1) for ix in FAM_IDX]); Fz, _ = lf.zscore(F); rf = lf.spectral(np.corrcoef(Fz.T)); s0d = Fz @ rf
    return d, Z, y, w0, s0c, s0d


def onehots(mut):
    rows, pos, aa = [], [], []
    for i, m in enumerate(mut):
        for g in MUT.finditer(m):
            rows.append(i); pos.append(int(g.group(2))); aa.append(g.group(3))
    assert len(set(rows)) == len(mut)
    pc, pu = pd.factorize(np.array(pos)); ac, au = pd.factorize(np.array(aa))
    n = len(mut); one = np.ones(len(rows))
    P = sparse.csr_matrix((one, (rows, pc)), shape=(n, len(pu))); A = sparse.csr_matrix((one, (rows, ac)), shape=(n, len(au)))
    return P, A


def dual_ridge(Fs, t):
    """Centered dual ridge: returns W (p x NL) with prediction = F @ W (+ const). Fs: k x p (uncentered), t: k."""
    Fc = Fs - Fs.mean(0); tc = t - t.mean(); K = Fc @ Fc.T
    e, U = np.linalg.eigh(K); Ut = U.T @ tc
    alpha = U @ (Ut[:, None] / (e[:, None] + LAMS[None, :]))      # k x NL, each column sums to ~0
    return Fc.T @ alpha


def assay_task(args):
    i, name, b0j, tb = args
    d, Z, y, w0, s0c, s0d = load(name); n = len(y)
    P1, A1 = onehots(d.mutant.tolist()); ven = Z[:, VEN]
    out = {"i": i, "n": n, "k0": spearman_cols(np.column_stack([Z[:, b0j], s0c, s0d]), y)}
    for k in KS:
        if n < k + 50: continue
        rng = np.random.default_rng([0, i, k]); res = np.empty((R, len(COLS))); cc = np.empty((R, 2)); chk = 0.0
        for r in range(R):
            S = rng.choice(n, k, replace=False); H = np.ones(n, bool); H[S] = False
            t = blom(y[S]); Zs = Z[S]
            # B1: best single on the labels, ties -> higher training-fold mean
            sl = spearman_cols(Zs, y[S]); sl = np.where(np.isnan(sl), -np.inf, sl)
            j1 = np.lexsort((-tb, -sl))[0]
            W2 = dual_ridge(Zs, t)
            # M1c / M1d: scalar c by OLS (with intercept), ridge on the residual
            def m1(s0):
                s = s0[S]; sc = s - s.mean(); c = (sc @ (t - t.mean())) / (sc @ sc)
                return c, dual_ridge(Zs, t - c * s)
            cC, WC = m1(s0c); cD, WD = m1(s0d); cc[r] = cC, cD
            # B3: VenusREM z + one-hot position + one-hot amino acid
            Fs = np.column_stack([ven[S], P1[S].toarray(), A1[S].toarray()]); W3 = dual_ridge(Fs, t)
            p3 = ven[:, None] * W3[0] + P1 @ W3[1:1 + P1.shape[1]] + A1 @ W3[1 + P1.shape[1]:]
            Pz = (Z @ np.column_stack([W2, cC * w0[:, None] + WC, WD]))[H]
            pred = np.column_stack([Z[H, b0j], Z[H, j1], Pz[:, :NL], p3[H], Pz[:, NL:2 * NL], cC * s0c[H],
                                    cD * s0d[H, None] + Pz[:, 2 * NL:], cD * s0d[H], s0c[H]])
            res[r] = spearman_cols(pred, y[H])
            # all k labels tied (CCDB_ECOLI at k = 8): fitted predictions are exactly constant -> no ranking information -> 0
            res[r][np.ptp(pred, axis=0) == 0] = 0.0
            assert not np.isnan(res[r]).any(), (name, k, r)
            chk = max(chk, abs(res[r, CI_["M1c_inf"]] - np.sign(cC) * res[r, CI_["s0c"]]))
        out[k] = res.mean(0); out[f"c_{k}"] = cc; out[f"chk_{k}"] = chk
    return out


def greedy(X, k, kind, eps=1e-6):
    n, p = X.shape; Ainv = np.eye(p) / eps; M = X.T @ X / n; sel = []; avail = np.ones(n, bool)
    for _ in range(k):
        Bm = X @ Ainv; lev = (Bm * X).sum(1)
        sc = lev if kind == "D" else ((Bm @ M) * Bm).sum(1) / (1 + lev)
        sc = np.where(avail, sc, -np.inf); j = int(np.argmax(sc)); sel.append(j); avail[j] = False
        u = Ainv @ X[j]; Ainv = Ainv - np.outer(u, u) / (1 + X[j] @ u)
    return np.array(sel)


def design_task(args):
    i, name, lam = args; k = 48
    d, Z, y, w0, s0c, s0d = load(name); n = len(y)
    e, V = np.linalg.eigh(Z.T @ Z); X = Z @ V[:, ::-1][:, :10]
    md = np.sqrt(((X / X.std(0)) ** 2).sum(1)); out = {"i": i, "n": n, "mahal_all_median": float(np.median(md))}
    for kind in ["D", "V"]:
        S = greedy(X, k, kind); H = np.ones(n, bool); H[S] = False; t = blom(y[S]); Zs = Z[S]
        s = s0c[S]; sc = s - s.mean(); c = (sc @ (t - t.mean())) / (sc @ sc)
        if np.isinf(lam): w = c * w0
        else:
            W = dual_ridge(Zs, t - c * s); w = c * w0 + W[:, int(np.argmin(np.abs(LAMS - lam)))]
        out[kind] = float(spearman_cols((Z @ w)[H][:, None], y[H])[0]); out[f"mahal_{kind}_median"] = float(np.median(md[S]))
        out[f"c_{kind}"] = float(c)
    return out


# ================================================================ main
if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rd = lambda p, **kw: pd.read_csv(p, float_precision="round_trip", **kw)
    OUT = os.path.join(ROOT, "results", "fewshot"); PL = os.path.join(ROOT, "plots", "fewshot")
    os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
    inv = rd(os.path.join(ROOT, "results", "labelfree", "inventory.csv"))
    assert set(inv[inv.used].model) == set(MODELS) and not inv[inv.used].flipped.any()  # no model flipped -> sign = +1
    SP = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0)[MODELS]
    ids = SP.index.to_numpy(); n_as = len(ids); assert n_as == 216
    fold = rd(os.path.join(ROOT, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    uni = rd(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[ids, "UniProt_ID"].to_numpy()
    prot = pd.factorize(uni)[0]
    TB = {f: SP.to_numpy()[fold != f].mean(0) for f in range(5)}
    B0J = {f: int(np.argmax(TB[f])) for f in range(5)}
    print("B0 per fold:", {f: MODELS[j] for f, j in B0J.items()}, flush=True)

    with Pool(WORKERS) as pool:
        res = pool.map(assay_task, [(i, ids[i], B0J[fold[i]], TB[fold[i]]) for i in range(n_as)], chunksize=1)
    nvar = np.array([r["n"] for r in res])

    # ---------------------------------------------------------- k = 0 sanity
    k0 = np.array([r["k0"] for r in res])
    s13 = rd(os.path.join(ROOT, "results", "labelfree", "task1_4_heldout.csv")).set_index("rule")["mean"]
    ref = {"B0 (a) best single, training folds": s13.iloc[0], "spectral (c)": s13.iloc[2], "family-aware (d)": s13.iloc[3]}
    san = pd.DataFrame([dict(rule=nm, script25=k0[:, j].mean(), script13=ref[nm], abs_diff=abs(k0[:, j].mean() - ref[nm]))
                        for j, nm in enumerate(ref)])
    san["pass_0.002"] = san.abs_diff < 0.002; san.to_csv(os.path.join(OUT, "sanity_k0.csv"), index=False); print(san.to_string(), flush=True)
    assert san["pass_0.002"].all(), "k=0 sanity failed"

    # ---------------------------------------------------------- per k: lambda choice on training folds, held-out series
    SS = np.random.SeedSequence(0).spawn(len(KS) + 3)
    def cl_weights(elig, ss):
        up, inv_ = np.unique(prot[elig], return_inverse=True)
        dr = np.random.default_rng(ss).integers(0, len(up), (B, len(up)))
        cnt = np.zeros((B, len(up))); np.add.at(cnt, (np.repeat(np.arange(B), len(up)), dr.ravel()), 1)
        return cnt[:, inv_]
    series, lamrows, nk, Wk, ELIG = {}, [], [], {}, {}
    elig0 = np.arange(n_as); Wk[0] = cl_weights(elig0, SS[-1]); ELIG[0] = elig0
    series[0] = {"B0": k0[:, 0], "M1c": k0[:, 1], "M1d": k0[:, 2]}
    nk.append(dict(k=0, n_assays=n_as, n_proteins=len(np.unique(prot)), excluded=""))
    for ki, k in enumerate(KS):
        elig = np.array([i for i in range(n_as) if k in res[i]]); ELIG[k] = elig
        Mk = np.array([res[i][k] for i in elig]); fk = fold[elig]
        nk.append(dict(k=k, n_assays=len(elig), n_proteins=len(np.unique(prot[elig])),
                       excluded=";".join(ids[i] for i in range(n_as) if i not in set(elig))))
        s = {"B0": Mk[:, CI_["B0"]], "B1": Mk[:, CI_["B1"]]}
        for m, cols in BLOCK.items():
            ix = [CI_[c] for c in cols]; v = np.empty(len(elig))
            for f in range(5):
                j = int(np.argmax(Mk[fk != f][:, ix].mean(0))); v[fk == f] = Mk[fk == f, ix[j]]
                lamrows.append(dict(k=k, method=m, test_fold=f, lambda_chosen=LAMLAB[m][j],
                                    train_mean_at_choice=Mk[fk != f][:, ix[j]].mean()))
            s[m] = v
        s["M1c_prior_only(lambda=inf)"] = Mk[:, CI_["M1c_inf"]]
        series[k] = s; Wk[k] = cl_weights(elig, SS[ki])
        chk = max(res[i][f"chk_{k}"] for i in elig); assert chk < 1e-9, ("lambda=inf check failed", k, chk)
        cneg = np.mean([(res[i][f"c_{k}"][:, 0] <= 0).mean() for i in elig])
        lamrows.append(dict(k=k, method="M1c", test_fold=-1, lambda_chosen="share of draws with c<=0",
                            train_mean_at_choice=cneg))
    pd.DataFrame(nk).to_csv(os.path.join(OUT, "n_assays_per_k.csv"), index=False)
    lam_df = pd.DataFrame(lamrows); lam_df.to_csv(os.path.join(OUT, "lambda_choices.csv"), index=False)

    def bstat(k, v):
        W = Wk[k]; b = W @ v / W.sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); return v.mean(), lo, hi, b
    lc = []
    for k in [0] + KS:
        for m, v in series[k].items():
            pt, lo, hi, _ = bstat(k, v)
            lc.append(dict(k=k, method=m, n_assays=len(v), mean_spearman=pt, ci_lo=lo, ci_hi=hi, mean_ci=f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"))
    lcd = pd.DataFrame(lc); lcd.to_csv(os.path.join(OUT, "learning_curve.csv"), index=False)

    # ---------------------------------------------------------- break-even
    be = []
    for k in KS:
        for bl in ["B0", "B1", "B2", "B3"]:
            pt, lo, hi, _ = bstat(k, series[k]["M1c"] - series[k][bl])
            be.append(dict(k=k, comparison=f"M1c - {bl}", diff=pt, ci_lo=lo, ci_hi=hi, diff_ci=f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]", ci_above_0=lo > 0))
        pt, lo, hi, _ = bstat(k, series[k]["M1d"] - series[k]["M1c"])
        be.append(dict(k=k, comparison="M1d - M1c", diff=pt, ci_lo=lo, ci_hi=hi, diff_ci=f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]", ci_above_0=lo > 0))
    bed = pd.DataFrame(be)
    kb0 = next((k for k in KS if bed[(bed.k == k) & (bed.comparison == "M1c - B0")].ci_above_0.iloc[0]), None)
    kall = next((k for k in KS if bed[(bed.k == k) & bed.comparison.isin([f"M1c - {b}" for b in ["B0", "B1", "B2", "B3"]])].ci_above_0.all()), None)
    b0_ge24 = all(bed[(bed.k == k) & (bed.comparison == "M1c - B0")].ci_above_0.iloc[0] for k in [24, 48, 96])
    bed = pd.concat([bed, pd.DataFrame([dict(k=-1, comparison="G7b break-even k (M1c > B0, CI > 0)", diff_ci=str(kb0)),
                                        dict(k=-1, comparison="G7b smallest k beating all four (all CIs > 0)", diff_ci=str(kall)),
                                        dict(k=-1, comparison="M1c beats B0 (CI > 0) at each of k = 24, 48, 96", diff_ci=str(b0_ge24))])])
    bed.to_csv(os.path.join(OUT, "breakeven.csv"), index=False)

    # ---------------------------------------------------------- G7 (k = 48)
    k = 48; elig = ELIG[k]; fk = fold[elig]; s = series[k]; BL = ["B0", "B1", "B2", "B3"]
    Bv = np.column_stack([s[b] for b in BL]); W = Wk[k]
    best = np.empty(len(elig)); chosen = {}
    for f in range(5):
        j = int(np.argmax(Bv[fk != f].mean(0))); chosen[f] = BL[j]; best[fk == f] = Bv[fk == f, j]
    g7 = (s["M1c"] - best).mean()
    gb = np.empty(B)
    for b in range(B):
        w = W[b]; bb = np.empty(len(elig))
        for f in range(5):
            tr = fk != f; j = int(np.argmax((w[tr] @ Bv[tr]) / w[tr].sum())); bb[fk == f] = Bv[fk == f, j]
        gb[b] = (w @ (s["M1c"] - bb)) / w.sum()
    lo, hi = np.percentile(gb, [2.5, 97.5]); G7 = bool(g7 >= 0.02 and lo > 0)
    pd.DataFrame([dict(k=48, n_assays=len(elig), best_baseline_by_fold=";".join(f"{f}:{chosen[f]}" for f in range(5)),
                       M1c_mean=s["M1c"].mean(), best_baseline_mean=best.mean(), diff=g7, ci_lo=lo, ci_hi=hi,
                       diff_ci=f"{g7:+.4f} [{lo:+.4f}, {hi:+.4f}]", G7_pass=G7, criterion="diff >= 0.02 and CI lower bound > 0")]).to_csv(
        os.path.join(OUT, "gate_g7.csv"), index=False)
    print("G7", G7, g7, lo, hi, chosen, "| break-even", kb0, "all", kall, flush=True)

    # ---------------------------------------------------------- design (G8)
    lam48 = {}
    for f in range(5):
        lab = lam_df[(lam_df.k == 48) & (lam_df.method == "M1c") & (lam_df.test_fold == f)].lambda_chosen.iloc[0]
        lam48[f] = np.inf if lab == "inf" else float(lab)
    with Pool(WORKERS) as pool:
        des = pool.map(design_task, [(i, ids[i], lam48[fold[i]]) for i in elig], chunksize=1)
    rnd = s["M1c"]; dD = np.array([x["D"] for x in des]); dV = np.array([x["V"] for x in des])
    dr = []
    for nm, v in [("random (mean of 20 draws)", rnd), ("D-optimal", dD), ("V-optimal", dV)]:
        pt, lo_, hi_, _ = bstat(48, v); dr.append(dict(row=nm, mean_spearman=pt, ci_lo=lo_, ci_hi=hi_, est_ci=f"{pt:.4f} [{lo_:.4f}, {hi_:.4f}]"))
    G8 = False
    for nm, v in [("D-optimal - random", dD - rnd), ("V-optimal - random", dV - rnd)]:
        pt, lo_, hi_, _ = bstat(48, v); G8 = G8 or lo_ > 0
        dr.append(dict(row=nm, mean_spearman=pt, ci_lo=lo_, ci_hi=hi_, est_ci=f"{pt:+.4f} [{lo_:+.4f}, {hi_:+.4f}]", ci_above_0=lo_ > 0))
    for kind in ["D", "V"]:
        dr.append(dict(row=f"median Mahalanobis (10 PCs) of {kind}-selected / all variants, mean over assays",
                       mean_spearman=np.mean([x[f"mahal_{kind}_median"] / x["mahal_all_median"] for x in des])))
        dr.append(dict(row=f"share of assays with c <= 0 under {kind}-optimal labels", mean_spearman=np.mean([x[f"c_{kind}"] <= 0 for x in des])))
    dr.append(dict(row="G8 (D or V beats random, CI > 0)", est_ci=str(G8)))
    pd.DataFrame(dr).to_csv(os.path.join(OUT, "design_comparison.csv"), index=False)
    pd.DataFrame({"DMS_id": ids[elig], "fold": fk, "M1c_random": rnd, "M1c_D": dD, "M1c_V": dV, "best_baseline": best,
                  **{m: s[m] for m in ["B0", "B1", "B2", "B3", "M1d"]}}).to_csv(os.path.join(OUT, "per_assay_k48.csv"), index=False)
    print("G8", G8, flush=True)

    # ---------------------------------------------------------- figure
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False})
    STY = {"M1c": ("#2a78d6", "o", "M1c spectral prior + ridge (primary)"), "M1d": ("#eb6834", "s", "M1d family-aware prior + ridge"),
           "B1": ("#1baf7a", "D", "B1 label-selected single model"), "B2": ("#eda100", "^", "B2 unshrunk ridge (95 models)"),
           "B3": ("#e87ba4", "v", "B3 augmented ridge (VenusREM + one-hot)")}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    v0 = lcd[(lcd.k == 0) & (lcd.method == "B0")].iloc[0]
    ax.axhspan(v0.ci_lo, v0.ci_hi, color="#d9d8d3", alpha=0.5, lw=0)
    ax.axhline(v0.mean_spearman, color=INK2, lw=1.4, ls="--", label=f"B0 VenusREM zero-shot, k = 0 ({v0.mean_spearman:.3f})")
    for m, (col, mk, lab) in STY.items():
        dd = lcd[lcd.method == m].sort_values("k")
        ax.fill_between(dd.k, dd.ci_lo, dd.ci_hi, color=col, alpha=0.13, lw=0)
        ax.plot(dd.k, dd.mean_spearman, color=col, marker=mk, lw=2, ms=6, mec=BG, mew=1, label=lab)
    ax.set_xticks([0] + KS); ax.set_xlabel("labeled variants per assay (k)")
    ax.set_ylabel("mean held-out Spearman (95% UniProt-clustered CI)"); ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Few-shot learning curve, 216 assays (k = 0: spectral prior only for M1c / M1d)", loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "learning_curve.png"), dpi=160); plt.close(fig)
    print("done", flush=True)

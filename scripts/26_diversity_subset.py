"""Sparse stacks, diversity and blocked splits (IMLO_DIVERSITY_SUBSET_BRIEF). Choices are frozen at the top of DIVERSITY_REPORT.md.
Usage: py -3.13 -I 26_diversity_subset.py <proteingym_dir> [workers=2]
Imports load / blom / spearman_cols / dual_ridge / MUT / MODELS / LAMS from scripts/25_fewshot_stack.py read-only
(which itself imports scripts/13_labelfree.py). Writes results/diversity/ and plots/diversity/ only.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
import importlib.util
import numpy as np, pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool

ROOT = sys.argv[1]; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
_sp = importlib.util.spec_from_file_location("fewshot25", os.path.join(ROOT, "scripts", "25_fewshot_stack.py"))
fs = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(fs)

KS = [16, 48, 96]; R = 20; RSEL = 5; POOL = 1000; B = 2000; MS = [1, 2, 3, 5, 8, 12]; MMAX = 12
LI = int(np.argmin(np.abs(fs.LAMS - 100.0))); LAM = float(fs.LAMS[LI]); assert LAM == 100.0
MODELS = fs.MODELS; M = len(MODELS); FAMILIES = fs.lf.FAMILIES; FAMS = list(FAMILIES)
FAMOF = np.array([next(i for i, f in enumerate(FAMS) if m in FAMILIES[f]) for m in MODELS])
BIG = [f for f in FAMS if len(FAMILIES[f]) >= 5]
NRAND = 200
_rr = np.random.default_rng([0, 26, 3]); RSUB = [np.sort(_rr.choice(M, 5, replace=False)) for _ in range(NRAND)]


def ridge(Fs, t): return fs.dual_ridge(Fs, t)[:, LI]


def spear(P, y):
    r = fs.spearman_cols(P, y); r[np.ptp(P, axis=0) == 0] = 0.0
    assert not np.isnan(r).any(); return r


def draws(i, n, k, nr=R):
    rng = np.random.default_rng([0, i, k]); return [rng.choice(n, k, replace=False) for _ in range(nr)]


def blocks(mut):
    mp = np.array([min(int(g.group(2)) for g in fs.MUT.finditer(m)) for m in mut])
    allpos = np.unique([int(g.group(2)) for m in mut for g in fs.MUT.finditer(m)])
    if len(allpos) < 10: return None
    bid = np.empty(allpos.max() + 1, int)
    for b, chunk in enumerate(np.array_split(allpos, 10)): bid[chunk] = b
    return bid[mp]


def blocked_draws(i, blk, k=48):
    rng = np.random.default_rng([0, i, k, 1]); out = []
    for _ in range(R):
        tri = rng.choice(10, 3, replace=False); cand = np.where(np.isin(blk, tri))[0]
        if len(cand) < k: return None
        S = rng.choice(cand, k, replace=False); out.append((S, ~np.isin(blk, tri)))
    return out


def weights_matrix(subs, ws):
    W = np.zeros((M, len(subs)))
    for j, (s, w) in enumerate(zip(subs, ws)): W[s, j] = w
    return W


# ---------------------------------------------------------------- pass A: everything that needs no selection
def pass_a(args):
    i, name, b0j = args
    d, Z, y, w0, s0c, s0d = fs.load(name); n = len(y)
    Rk = rankdata(Z, axis=0); ry = rankdata(y)
    Cm = np.corrcoef(np.column_stack([Rk, ry]).T); del Rk
    rv = Cm[:-1, -1]; PM = (Cm[:-1, :-1] - np.outer(rv, rv)) / np.sqrt(np.outer(1 - rv ** 2, 1 - rv ** 2))
    out = {"i": i, "n": n, "PM": PM}
    for k in KS:
        if n < k + 50: continue
        D = draws(i, n, k)
        used = np.unique(np.concatenate(D[:RSEL])); avail = np.setdiff1d(np.arange(n), used)
        pool = np.random.default_rng([0, i, k, 2]).choice(avail, min(POOL, len(avail)), replace=False)
        out[f"sel_{k}"] = dict(Zs=[Z[S] for S in D[:RSEL]], t=[fs.blom(y[S]) for S in D[:RSEL]], Zp=Z[pool], yp=y[pool])
        ev = np.empty((R, 2)); diag = []; rnd = np.empty((R, NRAND)); defl = np.empty(R)
        for r, S in enumerate(D):
            H = np.ones(n, bool); H[S] = False; t = fs.blom(y[S]); W2 = ridge(Z[S], t)
            ev[r] = spear(np.column_stack([Z[H, b0j], (Z @ W2)[H]]), y[H])
            if k == 48:
                Zc = Z[S] - Z[S].mean(0); e, V = np.linalg.eigh(Zc.T @ Zc); v1 = V[:, -1]
                cs = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
                diag.append((cs(W2, w0), abs(cs(W2, v1)), abs(cs(w0, v1))))
                Zd_S = Z[S] - np.outer(Z[S] @ v1, v1); Wd = ridge(Zd_S, t)
                defl[r] = spear(((Z @ Wd) - (Z @ v1) * (v1 @ Wd))[H][:, None], y[H])[0]
                Wr = weights_matrix(RSUB, [ridge(Z[S][:, s], t) for s in RSUB])
                for c0 in range(0, NRAND, 50):  # chunks of 50 subsets to bound memory on the largest assay
                    rnd[r, c0:c0 + 50] = spear((Z @ Wr[:, c0:c0 + 50])[H], y[H])
        out[f"ev_{k}"] = ev.mean(0)
        if k == 48:
            out["diag"] = np.array(diag).mean(0); out["defl"] = defl.mean(); out["rand200"] = rnd.mean(0)
            blk = blocks(d.mutant.tolist()); bd = None if blk is None else blocked_draws(i, blk)
            if bd is not None:
                eb = np.empty((R, 2))
                for r, (S, H) in enumerate(bd):
                    t = fs.blom(y[S]); W2 = ridge(Z[S], t)
                    eb[r] = spear(np.column_stack([Z[H, b0j], (Z @ W2)[H]]), y[H])
                out["blk"] = eb.mean(0)
            out["blk_reason"] = "ok" if bd is not None else ("<10 positions" if blk is None else "a drawn triple has <48 variants")
    return out


# ---------------------------------------------------------------- pass B: evaluate fold-specific subsets
def pass_b(args):
    i, name, subs = args          # subs: {key: list of model indices}; keys (k, label)
    d, Z, y, *_ = fs.load(name); n = len(y); out = {"i": i}
    for k in KS:
        if n < k + 50: continue
        keys = [kk for kk in subs if kk[0] == k]; D = draws(i, n, k); res = np.empty((R, len(keys)))
        for r, S in enumerate(D):
            H = np.ones(n, bool); H[S] = False; t = fs.blom(y[S])
            W = weights_matrix([subs[kk] for kk in keys], [ridge(Z[S][:, subs[kk]], t) for kk in keys])
            res[r] = spear((Z @ W)[H], y[H])
        out.update({kk: v for kk, v in zip(keys, res.mean(0))})
    blk = blocks(d.mutant.tolist()); bd = None if blk is None or n < 98 else blocked_draws(i, blk)
    if bd is not None:
        s5 = subs[(48, "m5")]; v = []
        for S, H in bd:
            t = fs.blom(y[S]); v.append(spear((Z[:, s5] @ ridge(Z[S][:, s5], t))[H][:, None], y[H])[0])
        out["blk_m5"] = float(np.mean(v))
    return out


# ---------------------------------------------------------------- selection (batched primal ridge, == dual_ridge)
def primal_batch(X, t):
    """X: (c, k, p) features, t: (k,) -> w (c, p), centered ridge with lambda = LAM."""
    Xc = X - X.mean(1, keepdims=True); tc = t - t.mean()
    A = np.einsum("ckp,ckq->cpq", Xc, Xc) + LAM * np.eye(X.shape[2])[None]
    return np.linalg.solve(A, np.einsum("ckp,k->cp", Xc, tc)[..., None])[..., 0]


def sel_scores(cache, C, cands):
    """mean selection Spearman over the RSEL draws for adding each candidate to C. returns (len(cands),)"""
    tot = np.zeros(len(cands))
    for Zs, t in zip(cache["Zs"], cache["t"]):
        X = np.concatenate([np.broadcast_to(Zs[:, C][None], (len(cands), Zs.shape[0], len(C))), Zs[:, cands].T[:, :, None]], axis=2)
        w = primal_batch(X, t)
        P = cache["Zp"][:, C] @ w[:, :len(C)].T + cache["Zp"][:, cands] * w[:, len(C)][None]
        tot += spear(P, cache["yp"])
    return tot / len(cache["t"])


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rd = lambda p, **kw: pd.read_csv(p, float_precision="round_trip", **kw)
    OUT = os.path.join(ROOT, "results", "diversity"); PL = os.path.join(ROOT, "plots", "diversity")
    os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
    SP = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0)[MODELS]
    ids = SP.index.to_numpy(); NA = len(ids)
    fold = rd(os.path.join(ROOT, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    prot = pd.factorize(rd(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[ids, "UniProt_ID"])[0]
    TB = {f: SP.to_numpy()[fold != f].mean(0) for f in range(5)}; B0J = {f: int(np.argmax(TB[f])) for f in range(5)}
    assert all(MODELS[j] == "VenusREM" for j in B0J.values())

    with Pool(WORKERS) as pool:
        A = pool.map(pass_a, [(i, ids[i], B0J[fold[i]]) for i in range(NA)], chunksize=1)

    # ---------------- sanity vs script 25
    lc25 = rd(os.path.join(ROOT, "results", "fewshot", "learning_curve.csv"))
    ref = {m: lc25[(lc25.k == 48) & (lc25.method == m)].mean_spearman.iloc[0] for m in ["B0", "B2"]}
    e48 = np.array([a["ev_48"] for a in A if "ev_48" in a])
    san = pd.DataFrame([dict(method=m, script26=e48[:, j].mean(), script25=ref[m], abs_diff=abs(e48[:, j].mean() - ref[m])) for j, m in enumerate(["B0", "B2"])])
    print(san.to_string(), flush=True); assert (san.abs_diff < 0.001).all(), "sanity failed"
    # primal == dual check
    c0 = A[0]["sel_48"]; Xt = c0["Zs"][0][:, [3, 17, 60]]
    assert np.allclose(primal_batch(Xt[None], c0["t"][0])[0], ridge(Xt, c0["t"][0]), atol=1e-10)

    # ---------------- greedy selection (shared cache across folds)
    ELIG = {k: np.array([i for i in range(NA) if f"sel_{k}" in A[i]]) for k in KS}
    memo = {}
    def scores_all(k, C, cands):
        key = (k, tuple(C), tuple(cands))
        if key not in memo: memo[key] = np.array([sel_scores(A[i][f"sel_{k}"], list(C), list(cands)) for i in ELIG[k]])
        return memo[key]
    def greedy(k, f, universe, mmax):
        C, path = [], []
        tr = fold[ELIG[k]] != f
        for _ in range(mmax):
            cands = [j for j in universe if j not in C]
            sc = scores_all(k, C, cands)[tr].mean(0); j = int(np.argmax(sc))
            C = C + [cands[j]]; path.append((cands[j], float(sc[j])))
        return path
    paths = {(k, f): greedy(k, f, list(range(M)), MMAX) for k in KS for f in range(5)}
    print("unrestricted greedy done", flush=True)
    fpaths = {(fam, f): greedy(48, f, [MODELS.index(m) for m in FAMILIES[fam]], 5) for fam in BIG for f in range(5)}
    chosen = []
    for (k, f), p in paths.items():
        for s, (j, sc) in enumerate(p, 1):
            chosen.append(dict(subset="unrestricted", k=k, test_fold=f, step=s, model=MODELS[j], family=FAMS[FAMOF[j]], selection_train_mean=sc))
    for (fam, f), p in fpaths.items():
        for s, (j, sc) in enumerate(p, 1):
            chosen.append(dict(subset=f"family: {fam}", k=48, test_fold=f, step=s, model=MODELS[j], family=FAMS[FAMOF[j]], selection_train_mean=sc))
    # (d) best model among families with >= 5 models + its 4 nearest family members by training-fold mean
    dsub = {}
    for f in range(5):
        okm = [j for j in range(M) if FAMS[FAMOF[j]] in BIG]; jb = max(okm, key=lambda j: (TB[f][j], -j))
        mem = [j for j in range(M) if FAMOF[j] == FAMOF[jb] and j != jb]
        near = sorted(mem, key=lambda j: (abs(TB[f][j] - TB[f][jb]), j))[:4]; dsub[f] = [jb] + near
        for s, j in enumerate(dsub[f], 1):
            chosen.append(dict(subset="(d) best-in-big-family + 4 nearest", k=48, test_fold=f, step=s, model=MODELS[j], family=FAMS[FAMOF[j]],
                               selection_train_mean=TB[f][j]))
    pd.DataFrame(chosen).to_csv(os.path.join(OUT, "chosen_models.csv"), index=False)
    bestfam = {f: max(BIG, key=lambda fam: (fpaths[(fam, f)][-1][1], -BIG.index(fam))) for f in range(5)}

    def subs_for(f):
        s = {(k, f"m{m}"): [j for j, _ in paths[(k, f)][:m]] for k in KS for m in MS}
        s.update({(48, f"fam:{fam}"): [j for j, _ in fpaths[(fam, f)]] for fam in BIG}); s[(48, "d")] = dsub[f]
        return s
    with Pool(WORKERS) as pool:
        Bres = pool.map(pass_b, [(i, ids[i], subs_for(fold[i])) for i in range(NA)], chunksize=1)

    # ---------------- statistics
    SS = np.random.SeedSequence(0).spawn(8)
    def clw(elig, ss):
        up, inv_ = np.unique(prot[elig], return_inverse=True)
        dr = np.random.default_rng(ss).integers(0, len(up), (B, len(up)))
        cnt = np.zeros((B, len(up))); np.add.at(cnt, (np.repeat(np.arange(B), len(up)), dr.ravel()), 1)
        return cnt[:, inv_]
    def st(W, v):
        b = W @ v / W.sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); return v.mean(), lo, hi, b
    f4 = lambda e, lo, hi, sg="": f"{e:{sg}.4f} [{lo:{sg}.4f}, {hi:{sg}.4f}]"
    WK = {k: clw(ELIG[k], SS[j]) for j, k in enumerate(KS)}
    rows = []; S1 = {}
    for k in KS:
        el = ELIG[k]; b0 = np.array([A[i][f"ev_{k}"][0] for i in el]); b2 = np.array([A[i][f"ev_{k}"][1] for i in el]); W = WK[k]
        _, _, _, bb0 = st(W, b0); _, _, _, bb2 = st(W, b2)
        for lab, v in [("B0 (VenusREM)", b0)] + [(f"m = {m}", np.array([Bres[i][(k, f'm{m}')] for i in el])) for m in MS] + [("B2 (95 models)", b2)]:
            pt, lo, hi, bv = st(W, v); dpt, dlo, dhi, _ = st(W, v - b2)
            frac = (v.mean() - b0.mean()) / (b2.mean() - b0.mean()); fb = (bv - bb0) / (bb2 - bb0); flo, fhi = np.percentile(fb, [2.5, 97.5])
            rows.append(dict(k=k, subset=lab, n_assays=len(el), mean_spearman=pt, ci_lo=lo, ci_hi=hi, mean_ci=f4(pt, lo, hi),
                             minus_B2=dpt, minus_B2_ci=f4(dpt, dlo, dhi, "+"), retained_fraction=frac, retained_ci=f4(frac, flo, fhi)))
            S1[(k, lab)] = v
    t1 = pd.DataFrame(rows); t1.to_csv(os.path.join(OUT, "sparse_stack.csv"), index=False)
    W48 = WK[48]; el48 = ELIG[48]; b0_48 = S1[(48, "B0 (VenusREM)")]; m5 = S1[(48, "m = 5")]; b2_48 = S1[(48, "B2 (95 models)")]
    g9d = st(W48, m5 - b0_48); G9 = bool(m5.mean() >= b2_48.mean() - 0.015 and g9d[0] >= 0.06 and g9d[1] > 0)

    # ---------------- Task 2
    PMs = {i: A[i]["PM"] for i in range(NA)}
    def rescorr(subf, el):
        return np.array([np.mean([PMs[i][a, b] for ai, a in enumerate(subf(fold[i])) for b in subf(fold[i])[ai + 1:]]) for i in el])
    t2 = []
    def add2(lab, v, rc=None, note=""):
        pt, lo, hi, _ = st(W48, v); dpt, dlo, dhi, _ = st(W48, m5 - v)
        r = dict(subset=lab, mean_spearman=pt, mean_ci=f4(pt, lo, hi), a_minus_this=dpt, a_minus_this_ci=f4(dpt, dlo, dhi, "+"), note=note)
        if rc is not None: rp, rlo, rhi, _ = st(W48, rc); r.update(residual_corr=rp, residual_corr_ci=f4(rp, rlo, rhi))
        t2.append(r)
    add2("(a) unrestricted greedy m=5", m5, rescorr(lambda f: [j for j, _ in paths[(48, f)][:5]], el48))
    famv = {}
    for fam in BIG:
        famv[fam] = np.array([Bres[i][(48, f"fam:{fam}")] for i in el48])
        add2(f"(b) {fam}", famv[fam], rescorr(lambda f, fam=fam: [j for j, _ in fpaths[(fam, f)]], el48))
    bf = np.array([famv[bestfam[fold[i]]][ii] for ii, i in enumerate(el48)])
    add2("(b) best single family, chosen per fold on training folds", bf, note=";".join(f"{f}:{bestfam[f]}" for f in range(5)))
    peek = max(BIG, key=lambda fam: famv[fam].mean())
    add2(f"(b) best single family by TEST mean (descriptive only, peeks): {peek}", famv[peek])
    r200 = np.array([A[i]["rand200"] for i in el48]).mean(0)
    t2.append(dict(subset="(c) 200 random 5-model subsets: mean of subset means [5th, 95th pct]", mean_spearman=r200.mean(),
                   mean_ci=f"{r200.mean():.4f} [{np.percentile(r200, 5):.4f}, {np.percentile(r200, 95):.4f}]"))
    add2("(d) best model in a >=5-model family + 4 nearest relatives (fallback)", np.array([Bres[i][(48, "d")] for i in el48]),
         note=";".join(f"{f}:{'+'.join(MODELS[j] for j in dsub[f])}" for f in range(5)))
    add2("B0 (VenusREM)", b0_48); add2("B2 (95 models)", b2_48)
    t2 = pd.DataFrame(t2); t2.to_csv(os.path.join(OUT, "diversity_compare.csv"), index=False)
    g10 = st(W48, m5 - bf); G10 = bool(g10[0] >= 0.01 and g10[1] > 0)

    # ---------------- Task 3
    elb = np.array([i for i in el48 if "blk" in A[i]]); Wb = clw(elb, SS[4])
    reasons = pd.Series([A[i].get("blk_reason", "n < 98") for i in range(NA) if "blk" not in A[i]]).value_counts().to_dict()
    blk = {"B0": np.array([A[i]["blk"][0] for i in elb]), "B2": np.array([A[i]["blk"][1] for i in elb]), "m5": np.array([Bres[i]["blk_m5"] for i in elb])}
    pos = {i: ii for ii, i in enumerate(el48)}
    rndv = {"B0": b0_48[[pos[i] for i in elb]], "B2": b2_48[[pos[i] for i in elb]], "m5": m5[[pos[i] for i in elb]]}
    t3 = []
    for split, dd in [("blocked", blk), ("random (same assays)", rndv)]:
        for mth in ["B0", "B2", "m5"]:
            pt, lo, hi, _ = st(Wb, dd[mth]); t3.append(dict(split=split, method=mth, n_assays=len(elb), mean_spearman=pt, ci_lo=lo, ci_hi=hi, mean_ci=f4(pt, lo, hi)))
        for a_, b_ in [("B2", "B0"), ("m5", "B0"), ("m5", "B2")]:
            pt, lo, hi, _ = st(Wb, dd[a_] - dd[b_]); t3.append(dict(split=split, method=f"{a_} - {b_}", n_assays=len(elb), mean_spearman=pt, ci_lo=lo, ci_hi=hi, mean_ci=f4(pt, lo, hi, "+")))
    pt, lo, hi, _ = st(Wb, (blk["B2"] - blk["B0"]) - (rndv["B2"] - rndv["B0"]))
    t3.append(dict(split="blocked minus random", method="(B2 - B0)", n_assays=len(elb), mean_spearman=pt, ci_lo=lo, ci_hi=hi, mean_ci=f4(pt, lo, hi, "+")))
    t3.append(dict(split="excluded", method=str(reasons), n_assays=NA - len(elb)))
    t3 = pd.DataFrame(t3); t3.to_csv(os.path.join(OUT, "blocked_splits.csv"), index=False)
    g11 = st(Wb, blk["B2"] - blk["B0"]); G11 = bool(g11[0] >= 0.04 and g11[1] > 0)

    # ---------------- Task 4
    dg = np.array([A[i]["diag"] for i in el48]); dfl = np.array([A[i]["defl"] for i in el48])
    def wmed(v, w):
        o = np.argsort(v, kind="stable"); cw = np.cumsum(w[o]); return v[o][np.searchsorted(cw, cw[-1] / 2)]
    t4 = []
    for j, nm in enumerate(["cos(beta_B2, w0) signed", "|cos(beta_B2, v1)|", "|cos(w0, v1)|"]):
        v = dg[:, j]; bm = np.array([wmed(v, W48[b]) for b in range(B)]); lo, hi = np.percentile(bm, [2.5, 97.5])
        t4.append(dict(quantity=nm, median_over_assays=float(np.median(v)), ci=f"[{lo:.4f}, {hi:.4f}]", mean_over_assays=v.mean()))
    pt, lo, hi, bd_ = st(W48, dfl); t4.append(dict(quantity="deflated ridge (top eigen-direction of labeled Z removed): mean Spearman", median_over_assays=np.nan, ci=f4(pt, lo, hi), mean_over_assays=pt))
    _, _, _, bb0 = st(W48, b0_48); _, _, _, bb2 = st(W48, b2_48)
    fr = (dfl.mean() - b0_48.mean()) / (b2_48.mean() - b0_48.mean()); flo, fhi = np.percentile((bd_ - bb0) / (bb2 - bb0), [2.5, 97.5])
    t4.append(dict(quantity="deflated: fraction of B2's gain over B0 retained", median_over_assays=np.nan, ci=f"{fr:.4f} [{flo:.4f}, {fhi:.4f}]", mean_over_assays=fr))
    pt, lo, hi, _ = st(W48, dfl - b2_48); t4.append(dict(quantity="deflated minus B2", median_over_assays=np.nan, ci=f4(pt, lo, hi, "+"), mean_over_assays=pt))
    pd.DataFrame(t4).to_csv(os.path.join(OUT, "spectral_diag.csv"), index=False)

    gates = pd.DataFrame([
        dict(gate="G9", passed=G9, key=f"rho5 {m5.mean():.4f} vs rho95-0.015 {b2_48.mean() - 0.015:.4f}; rho5-B0 {f4(g9d[0], g9d[1], g9d[2], '+')}"),
        dict(gate="G10", passed=G10, key=f"(a) - best single family (per fold: {';'.join(bestfam[f] for f in range(5))}) {f4(g10[0], g10[1], g10[2], '+')}"),
        dict(gate="G11", passed=G11, key=f"blocked B2 - B0 {f4(g11[0], g11[1], g11[2], '+')} on {len(elb)} assays")])
    gates.to_csv(os.path.join(OUT, "gates.csv"), index=False); print(gates.to_string(), flush=True)

    # ---------------- figures
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False})
    KC = {16: "#eda100", 48: "#2a78d6", 96: "#1baf7a"}; KM = {16: "^", 48: "o", 96: "D"}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for k in KS:
        dd = t1[(t1.k == k) & t1.subset.str.startswith("m =")]; xm = [int(s.split("=")[1]) for s in dd.subset]
        ax.fill_between(xm, dd.ci_lo, dd.ci_hi, color=KC[k], alpha=0.13, lw=0)
        ax.plot(xm, dd.mean_spearman, color=KC[k], marker=KM[k], lw=2, ms=6, mec=BG, label=f"k = {k}: m-model stack")
        b2r = t1[(t1.k == k) & (t1.subset == "B2 (95 models)")].iloc[0]; ax.axhline(b2r.mean_spearman, color=KC[k], lw=1, ls=":")
    b0r = t1[(t1.k == 48) & (t1.subset == "B0 (VenusREM)")].iloc[0]
    ax.axhline(b0r.mean_spearman, color=INK2, lw=1.4, ls="--", label=f"B0 VenusREM zero-shot ({b0r.mean_spearman:.3f})")
    ax.plot([], [], color=INK2, ls=":", label="B2, all 95 models (dotted, colour = k)")
    ax.set_xticks(MS); ax.set_xlabel("models in the stack (m), greedy on training folds"); ax.set_ylabel("mean held-out Spearman (95% clustered CI)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Sparse stacks: Spearman vs number of models", loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "sparse_stack_vs_m.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.4)); bars = t2[~t2.subset.str.contains("TEST mean")].reset_index(drop=True)
    ys = np.arange(len(bars))[::-1]
    for y_, r in zip(ys, bars.itertuples()):
        col = "#2a78d6" if r.subset.startswith("(a)") else "#eb6834" if r.subset.startswith("(b)") else "#1baf7a" if r.subset.startswith("(c)") else "#e87ba4" if r.subset.startswith("(d)") else "#a3a29d"
        ax.barh(y_, r.mean_spearman, color=col, height=0.7)
        ax.text(r.mean_spearman + 0.003, y_, r.mean_ci, va="center", fontsize=7, color=INK2)
    ax.set_yticks(ys, [s if len(s) < 52 else s[:50] + "..." for s in bars.subset], fontsize=7.5)
    ax.set_xlim(0.40, max(bars.mean_spearman) + 0.09); ax.set_xlabel("mean held-out Spearman, k = 48 (215 assays)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_title("Task 2: 5-model subsets, diverse vs single-family vs random", loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "diversity_bars.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.6)); xm = np.arange(3); wdt = 0.36
    for o, (split, col) in enumerate([("random (same assays)", "#2a78d6"), ("blocked", "#eb6834")]):
        dd = t3[(t3.split == split) & t3.method.isin(["B0", "B2", "m5"])].set_index("method").loc[["B0", "B2", "m5"]]
        ax.bar(xm + (o - 0.5) * wdt, dd.mean_spearman, wdt, color=col, label=f"{split} split")
        ax.errorbar(xm + (o - 0.5) * wdt, dd.mean_spearman, yerr=[dd.mean_spearman - dd.ci_lo, dd.ci_hi - dd.mean_spearman], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.set_xticks(xm, ["B0 VenusREM", "B2 ridge, 95 models", "m = 5 stack"]); ax.set_ylim(0.3, None)
    ax.set_ylabel("mean held-out Spearman (95% clustered CI)"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title(f"k = 48: random vs position-blocked splits ({len(elb)} assays)", loc="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "blocked_vs_random.png"), dpi=160); plt.close(fig)
    print("done", flush=True)

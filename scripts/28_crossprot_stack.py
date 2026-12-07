"""Cross-protein stacking over 95 zero-shot models (IMLO next experiment v2). Choices are listed at the top of CROSSPROT_REPORT.md.
Usage: py -3.13 -P 28_crossprot_stack.py <proteingym_dir> <stage> [workers=8]
  stages (run in order): prep | inner | test | fewshot | report
Imports read_assay / zscore / spectral / FAMILIES (script 13), blom / spearman_cols / dual_ridge / MUT / LAMS (script 25) and
blocks / blocked_draws (script 26) read-only. Writes results/crossprot/, plots/crossprot/ and the per-assay cache only.
Cache dir: env CROSSPROT_CACHE (default results/crossprot/_cache); it is rebuilt by 'prep'.
HARD RULE: no UniProt ID on both sides of any split. The v2 folds violate it (21 proteins span folds), so new UniProt-grouped
folds are built here and used for every outer and inner split.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # numpy single-threaded; HistGradientBoosting raises OpenMP threads itself (threadpoolctl)
sys.dont_write_bytecode = True
import importlib.util, pickle, time, re
import numpy as np, pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool

ROOT = sys.argv[1]; STAGE = sys.argv[2] if len(sys.argv) > 2 else "prep"; WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
sys.argv = [sys.argv[0], ROOT]
_sp = importlib.util.spec_from_file_location("diversity26", os.path.join(ROOT, "scripts", "26_diversity_subset.py"))
dv = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(dv)
fs = dv.fs; lf = fs.lf

OUT = os.path.join(ROOT, "results", "crossprot"); PL = os.path.join(ROOT, "plots", "crossprot")
CACHE = os.environ.get("CROSSPROT_CACHE", os.path.join(OUT, "_cache"))
MODELS = fs.MODELS; M = len(MODELS); FAMILIES = lf.FAMILIES; FAMS = list(FAMILIES)
FAMOF = np.array([next(i for i, f in enumerate(FAMS) if m in FAMILIES[f]) for m in MODELS])
CAP = 5000; B = 2000; NF = 5
CST = ["Activity", "Binding", "Expression", "OrganismalFitness", "Stability"]; TAX = ["Human", "Eukaryote", "Prokaryote", "Virus"]
AA = "ARNDCQEGHILKMFPSTWYV"
_BL = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
BLOSUM = np.array([[int(x) for x in r.split()] for r in _BL.splitlines()]); assert BLOSUM.shape == (20, 20) and (BLOSUM == BLOSUM.T).all()
AAI = {a: i for i, a in enumerate(AA)}
# ridge grids
LG = 10.0 ** np.arange(-2, 5.01, 0.5)                 # global penalty (15 values)
LT = np.array([1.0, 10.0, 100.0, 1e3, 1e4, np.inf])   # per-type shift penalty (inf = no shift)
# HistGradientBoosting grid (A3)
HGB_GRID = [dict(max_leaf_nodes=15, min_samples_leaf=200), dict(max_leaf_nodes=63, min_samples_leaf=1000)]
HGB_STAGES = [50, 100, 200, 300]
NFI = 3                                               # inner folds (UniProt-grouped), shared by A1/A2/A3
HGB_THREADS = 16
MS = [1, 2, 3, 5, 10, 20, 40, 95]; NRS = 20; NR_A3 = 5   # NR_A3: random subsets per m for the A3 refits (cost)
KS3 = [0, 4, 8, 16, 24, 48, 96]; R3 = 20
rd = lambda p, **kw: pd.read_csv(p, float_precision="round_trip", **kw)


def spear(P, y):
    P = np.asarray(P, float)
    if P.ndim == 1: P = P[:, None]
    r = fs.spearman_cols(P, y); r[np.ptp(P, axis=0) == 0] = 0.0
    assert not np.isnan(r).any(); return r


def grouped_folds(groups, nf, seed):
    """assign whole groups to nf folds: groups by size desc (ties shuffled with seed), each to the currently smallest fold"""
    ug, cnt = np.unique(groups, return_counts=True)
    perm = np.random.default_rng(seed).permutation(len(ug)); order = perm[np.argsort(-cnt[perm], kind="stable")]
    size = np.zeros(nf, int); gf = {}
    for g in order:
        f = int(np.argmin(size)); gf[ug[g]] = f; size[f] += cnt[g]
    return np.array([gf[g] for g in groups])


def variant_feats(mut, L):
    wt, mt, bl, rp, nm = [], [], [], [], []
    for m in mut:
        g = list(fs.MUT.finditer(m)); assert g, m
        w0, p0, a0 = g[0].group(1), int(g[0].group(2)), g[0].group(3)
        wt.append(AAI.get(w0, np.nan)); mt.append(AAI.get(a0, np.nan))
        b = [BLOSUM[AAI[x.group(1)], AAI[x.group(3)]] for x in g if x.group(1) in AAI and x.group(3) in AAI]
        bl.append(np.mean(b) if b else np.nan); rp.append(np.mean([int(x.group(2)) for x in g]) / L); nm.append(len(g))
    return np.column_stack([wt, mt, bl, rp, nm]).astype(float)


def load_meta():
    SP = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0)[MODELS]
    ids = SP.index.to_numpy(); assert len(ids) == 216
    dm = rd(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[ids]
    t = rd(os.path.join(ROOT, "results", "per_assay_per_model_spearman.csv")).drop_duplicates("DMS_id").set_index("DMS_id").loc[ids]
    RHO = rd(os.path.join(ROOT, "results", "labelfree", "per_assay_rho_hat.csv"), index_col=0).loc[ids, MODELS]
    meta = pd.DataFrame({"DMS_id": ids, "UniProt_ID": dm.UniProt_ID.to_numpy(), "cst": t.coarse_selection_type.to_numpy(), "taxon": dm.taxon.to_numpy(),
                         "log10_neff_l": np.log10(dm.MSA_Neff_L.to_numpy(float)), "log10_len": np.log10(dm.seq_len.to_numpy(float)), "seq_len": dm.seq_len.to_numpy(int)})
    meta["prot"] = pd.factorize(meta.UniProt_ID)[0]
    meta["fold"] = grouped_folds(meta.UniProt_ID.to_numpy(), NF, 0)
    meta["cst_i"] = meta.cst.map({c: i for i, c in enumerate(CST)}); meta["tax_i"] = meta.taxon.map({c: i for i, c in enumerate(TAX)})
    assert meta.cst_i.notna().all() and meta.tax_i.notna().all()
    assert (meta.groupby("UniProt_ID").fold.nunique() == 1).all()
    return meta, SP.to_numpy(), RHO.to_numpy()


def cpath(name, kind): return os.path.join(CACHE, f"{name}.{kind}.npy")


# ======================================================================= prep
def prep_task(args):
    i, name, L = args
    d = lf.read_assay(name, MODELS + ["mutant"])
    X = d[MODELS].to_numpy(float); Z, ok = lf.zscore(X); assert ok.all()
    y = d.DMS_score.to_numpy(float); n = len(y); assert not np.isnan(y).any()
    cap = np.sort(np.random.default_rng([0, 28, i]).choice(n, min(n, CAP), replace=False))
    vf = variant_feats(d.mutant.tolist(), L)
    np.save(cpath(name, "Z"), Z.astype(np.float32)); np.save(cpath(name, "y"), y); np.save(cpath(name, "cap"), cap); np.save(cpath(name, "vf"), vf)
    with open(cpath(name, "mut").replace(".npy", ".pkl"), "wb") as fh: pickle.dump(d.mutant.tolist(), fh)
    return dict(i=i, n=n, sp=spear(Z, y), avg=spear(Z.mean(1), y)[0], vf_nan=int(np.isnan(vf).any(1).sum()))


def load_assay(name, full=True):
    Z = np.load(cpath(name, "Z"), mmap_mode=None if full else "r"); y = np.load(cpath(name, "y")); cap = np.load(cpath(name, "cap"))
    vf = np.load(cpath(name, "vf")); return Z, y, cap, vf


def load_mut(name):
    with open(cpath(name, "mut").replace(".npy", ".pkl"), "rb") as fh: return pickle.load(fh)


# ======================================================================= bootstrap
def cl_weights(prot, seed):
    up, inv_ = np.unique(prot, return_inverse=True)
    dr = np.random.default_rng(seed).integers(0, len(up), (B, len(up)))
    cnt = np.zeros((B, len(up))); np.add.at(cnt, (np.repeat(np.arange(B), len(up)), dr.ravel()), 1)
    return cnt[:, inv_]


def bstat(W, v):
    b = W @ v / W.sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); return v.mean(), lo, hi


def fmt(pt, lo, hi, sign=False):
    s = "+" if sign else ""; return f"{pt:{s}.4f} [{lo:{s}.4f}, {hi:{s}.4f}]"


# ======================================================================= ridge machinery (A1 / A2)
# per-assay design X_i = [1, z (95), z*rho_i (95)] on capped rows, weight 1/n_cap -> per-assay Gram G_i (191x191), b_i (191)
P1 = 1 + 2 * M                                   # 191
PF = P1 + len(CST) * M                           # 666: + per-type shift on z
SRC = np.concatenate([np.arange(P1), 1 + np.arange(M)])


def tmap(c): return np.concatenate([np.arange(P1), P1 + c * M + np.arange(M)])


def design(Z, rho): return np.column_stack([np.ones(len(Z)), Z, Z * rho[None, :]])


def type_sums(G, b, cst, tr):
    GS = np.zeros((len(CST), P1, P1)); BS = np.zeros((len(CST), P1)); has = np.zeros(len(CST), bool)
    for c in range(len(CST)):
        sel = tr & (cst == c)
        if sel.any(): GS[c] = G[sel].sum(0); BS[c] = b[sel].sum(0); has[c] = True
    return GS, BS, has


def solve_ts(TS, lg, lt, kind, sub=None):
    """weights for A1 ('A1': [1, z]) or A2 ('A2': [1, z, z*rho, per-type shifts on z]) from per-type Gram sums TS;
    sub restricts to a model subset. Returns a full-length PF vector (zeros outside the subset)."""
    GS, BS, has = TS; zi = np.arange(M) if sub is None else np.asarray(sub); k = len(zi)
    if kind == "A1":
        ix = np.concatenate([[0], 1 + zi]); Gt = GS.sum(0); w = np.linalg.solve(Gt[np.ix_(ix, ix)] + np.diag(np.r_[1e-8, np.full(k, lg)]), BS.sum(0)[ix])
        out = np.zeros(PF); out[ix] = w; return out
    gix = np.concatenate([[0], 1 + zi, 1 + M + zi])
    if np.isinf(lt):
        Gt = GS.sum(0); w = np.linalg.solve(Gt[np.ix_(gix, gix)] + np.diag(np.r_[1e-8, np.full(2 * k, lg)]), BS.sum(0)[gix])
        out = np.zeros(PF); out[gix] = w; return out
    ng = len(gix); dim = ng + len(CST) * k; Gf = np.zeros((dim, dim)); bf = np.zeros(dim); src = np.concatenate([gix, 1 + zi])
    for c in range(len(CST)):
        if not has[c]: continue
        dst = np.concatenate([np.arange(ng), ng + c * k + np.arange(k)])
        Gf[np.ix_(dst, dst)] += GS[c][np.ix_(src, src)]; bf[dst] += BS[c][src]
    w = np.linalg.solve(Gf + np.diag(np.r_[1e-8, np.full(2 * k, lg), np.full(len(CST) * k, lt)]), bf)
    out = np.zeros(PF); out[gix] = w[:ng]
    for c in range(len(CST)): out[P1 + c * M + zi] = w[ng + c * k: ng + (c + 1) * k]
    return out


def solve_ridge(G, b, cst, tr, lg, lt, kind, sub=None): return solve_ts(type_sums(G, b, cst, tr), lg, lt, kind, sub)


def ridge_predict(W, Z, rho, c):
    """W: (PF, q) -> predictions (n, q) for an assay of type c"""
    return np.column_stack([np.ones(len(Z)), Z, Z * rho[None, :], Z]) @ W[tmap(c)]


if __name__ == "__main__" and STAGE == "prep":
    os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    meta, SP, RHO = load_meta(); ids = meta.DMS_id.to_numpy(); n_as = len(ids)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        res = pool.map(prep_task, [(i, ids[i], meta.seq_len.iloc[i]) for i in range(n_as)], chunksize=1)
    print(f"prep read {n_as} assays in {time.time() - t0:.0f}s", flush=True)
    spz = np.array([r["sp"] for r in res]); dmax = np.abs(spz - SP).max()
    print("max |Spearman(cache) - script 13 csv| over 216x95:", dmax); assert dmax < 1e-6
    meta["n"] = [r["n"] for r in res]; meta["n_cap"] = np.minimum(meta.n, CAP)
    meta["vf_nan_rows"] = [r["vf_nan"] for r in res]
    meta.to_csv(os.path.join(OUT, "folds_and_meta.csv"), index=False)
    v2 = rd(os.path.join(ROOT, "results", "theory_fit_v2", "deployment_per_assay.csv")).set_index("DMS_id").loc[ids, "fold"].to_numpy(int)
    span = pd.Series(v2, index=meta.UniProt_ID).groupby(level=0).nunique()
    TB = {f: SP[meta.fold.to_numpy() != f].mean(0) for f in range(NF)}; b0 = {f: MODELS[int(np.argmax(TB[f]))] for f in range(NF)}
    ho_b0 = np.array([SP[i, int(np.argmax(TB[meta.fold.iloc[i]]))] for i in range(n_as)]); avg = np.array([r["avg"] for r in res])
    san = pd.DataFrame([dict(check="v2 folds: proteins spanning >1 fold", value=int((span > 1).sum()), reference="must be 0 -> re-split"),
                        dict(check="new folds: proteins spanning >1 fold", value=int((meta.groupby("UniProt_ID").fold.nunique() > 1).sum()), reference="0"),
                        dict(check="new folds: assays per fold", value=";".join(str(x) for x in np.bincount(meta.fold)), reference=""),
                        dict(check="new folds: proteins per fold", value=";".join(str(x) for x in meta.groupby("fold").UniProt_ID.nunique()), reference=""),
                        dict(check="B0 model per new fold", value=";".join(b0.values()), reference="VenusREM"),
                        dict(check="B0 held-out mean (new folds)", value=round(ho_b0.mean(), 4), reference=0.5349),
                        dict(check="plain average mean", value=round(avg.mean(), 4), reference=0.5220),
                        dict(check="assays with any unparsed variant feature", value=int((meta.vf_nan_rows > 0).sum()), reference="")])
    san.to_csv(os.path.join(OUT, "sanity.csv"), index=False); print(san.to_string(index=False))
    assert abs(ho_b0.mean() - 0.5349) < 5e-4 and abs(avg.mean() - 0.5220) < 5e-4
    print("prep done")


# ======================================================================= shared: capped training data, HGB features
NCAT = [2 * M, 2 * M + 1, 2 * M + 4, 2 * M + 5]          # cst, taxon, wild-type aa, mutant aa


def hgb_feats(Z, rho, mrow, vf):
    """[z (95), rho_hat (95), cst, taxon, log10 Neff/L, log10 length, wt aa, mut aa, BLOSUM62, rel. position, n mutations]"""
    n = len(Z); m = np.tile([mrow.cst_i, mrow.tax_i, mrow.log10_neff_l, mrow.log10_len], (n, 1))
    return np.column_stack([Z, np.tile(rho, (n, 1)), m, vf]).astype(np.float32)


def load_capped(meta, RHO):
    D = []
    for i, name in enumerate(meta.DMS_id):
        Z, y, cap, vf = load_assay(name); t = fs.blom(y)
        D.append(dict(Z=Z[cap].astype(float), y=y[cap], t=t[cap], vf=vf[cap]))
    return D


def grams(D, RHO):
    G = np.empty((len(D), P1, P1)); b = np.empty((len(D), P1))
    for i, d in enumerate(D):
        X = design(d["Z"], RHO[i]); n = len(X); G[i] = X.T @ X / n; b[i] = X.T @ d["t"] / n
    return G, b


def inner_assign(fold, uni, f):
    tr = np.where(fold != f)[0]; inn = np.full(len(fold), -1); inn[tr] = grouped_folds(uni[tr], NFI, [0, 28, f]); return inn


def hgb_model(cfg, max_iter):
    from sklearn.ensemble import HistGradientBoostingRegressor
    cat = np.zeros(2 * M + 9, bool); cat[NCAT] = True
    return HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.1, max_iter=max_iter, l2_regularization=1.0, early_stopping=False,
                                         categorical_features=cat, random_state=0, **cfg)


def hgb_fit(F, t, w, tr_rows, cfg, max_iter):
    from threadpoolctl import threadpool_limits
    m = hgb_model(cfg, max_iter); ww = w[tr_rows]
    with threadpool_limits(limits=HGB_THREADS, user_api="openmp"): m.fit(F[tr_rows], t[tr_rows], sample_weight=ww / ww.mean())
    return m


if __name__ == "__main__" and STAGE == "inner":
    meta = rd(os.path.join(OUT, "folds_and_meta.csv")); _, SP, RHO = load_meta(); n_as = len(meta)
    fold = meta.fold.to_numpy(); cst = meta.cst_i.to_numpy(int); uni = meta.UniProt_ID.to_numpy()
    t0 = time.time(); D = load_capped(meta, RHO); G, b = grams(D, RHO)
    np.savez(os.path.join(CACHE, "grams.npz"), G=G, b=b)
    rows_of = np.repeat(np.arange(n_as), [len(d["t"]) for d in D]); starts = np.r_[0, np.cumsum([len(d["t"]) for d in D])]
    F = np.vstack([hgb_feats(d["Z"], RHO[i], meta.iloc[i], d["vf"]) for i, d in enumerate(D)])
    T = np.concatenate([d["t"] for d in D]); Wr = 1.0 / np.bincount(rows_of)[rows_of]
    print(f"capped rows {len(T)}, features {F.shape[1]}, load {time.time() - t0:.0f}s", flush=True)

    def inner_folds(f):
        return inner_assign(fold, uni, f)

    rows = []; choice = {}; sc_store = {}
    for f in range(NF):
        inn = inner_folds(f); assert all(len(set(inn[uni == u])) == 1 for u in np.unique(uni[fold != f]))
        # ---- A1 / A2 (ridge)
        s1 = np.full((n_as, len(LG)), np.nan); s2 = np.full((n_as, len(LG), len(LT)), np.nan)
        for g in range(NFI):
            trg = (inn >= 0) & (inn != g); teg = np.where(inn == g)[0]
            TS = type_sums(G, b, cst, trg)
            W1 = np.column_stack([solve_ts(TS, lg, np.inf, "A1") for lg in LG])
            W2 = np.column_stack([solve_ts(TS, lg, lt, "A2") for lg in LG for lt in LT])
            for i in teg:
                Zc = D[i]["Z"]; s1[i] = spear(ridge_predict(W1, Zc, RHO[i], cst[i]), D[i]["y"])
                s2[i] = spear(ridge_predict(W2, Zc, RHO[i], cst[i]), D[i]["y"]).reshape(len(LG), len(LT))
        tr = fold != f; m1 = s1[tr].mean(0); m2 = s2[tr].mean(0)
        j1 = int(np.argmax(m1)); j2 = np.unravel_index(int(np.argmax(m2)), m2.shape)
        choice[(f, "A1")] = dict(lg=LG[j1], lt=np.inf, inner=m1[j1]); choice[(f, "A2")] = dict(lg=LG[j2[0]], lt=LT[j2[1]], inner=m2[j2])
        sc_store[(f, "A1")] = s1; sc_store[(f, "A2")] = s2
        print(f"fold {f}: A1 lg={LG[j1]:g} inner={m1[j1]:.4f} | A2 lg={LG[j2[0]]:g} lt={LT[j2[1]]:g} inner={m2[j2]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        # ---- A3 (HistGradientBoosting): configs x staged iterations
        s3 = np.full((n_as, len(HGB_GRID), len(HGB_STAGES)), np.nan)
        for g in range(NFI):
            trg = (inn >= 0) & (inn != g); teg = np.where(inn == g)[0]; trr = trg[rows_of]
            for ci, cfg in enumerate(HGB_GRID):
                t1 = time.time(); mdl = hgb_fit(F, T, Wr, trr, cfg, max(HGB_STAGES))
                with open(os.path.join(CACHE, f"hgb_inner_f{f}_g{g}_c{ci}.pkl"), "wb") as fh: pickle.dump(mdl, fh)
                ter = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in teg])
                st = {it + 1: p for it, p in enumerate(mdl.staged_predict(F[ter])) if it + 1 in HGB_STAGES}
                for si, s in enumerate(HGB_STAGES):
                    for i in teg:
                        a, z = starts[i] - 0, starts[i + 1]; loc = np.searchsorted(ter, np.arange(a, z))
                        s3[i, ci, si] = spear(st[s][loc], D[i]["y"])[0]
                print(f"  fold {f} inner {g} cfg {cfg}: fit+eval {time.time() - t1:.0f}s", flush=True)
        m3 = s3[tr].mean(0); j3 = np.unravel_index(int(np.argmax(m3)), m3.shape)
        choice[(f, "A3")] = dict(cfg=HGB_GRID[j3[0]], ci=int(j3[0]), stage=HGB_STAGES[j3[1]], inner=m3[j3]); sc_store[(f, "A3")] = s3
        print(f"fold {f}: A3 {HGB_GRID[j3[0]]} iters={HGB_STAGES[j3[1]]} inner={m3[j3]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        for meth in ["A1", "A2", "A3"]:
            c = choice[(f, meth)]; rows.append(dict(fold=f, method=meth, inner_cv_mean_spearman=c["inner"],
                                                     hyperparameters=str({k: v for k, v in c.items() if k not in ("inner", "ci")})))
    ic = pd.DataFrame(rows); ic.to_csv(os.path.join(OUT, "task1_inner_cv.csv"), index=False)
    agg = ic.groupby("method").inner_cv_mean_spearman.mean(); head = agg.idxmax()
    pd.DataFrame({"method": agg.index, "mean_inner_cv_over_5_outer_folds": agg.values, "headline": agg.index == head}).to_csv(
        os.path.join(OUT, "task1_headline_choice.csv"), index=False)
    print(agg.to_string(), "\nHEADLINE =", head, "(decided from inner CV only; no test fold has been scored)", flush=True)
    with open(os.path.join(OUT, "inner_choice.pkl"), "wb") as fh: pickle.dump(dict(choice=choice, headline=head, sc=sc_store), fh)
    # ---- outer refits with chosen hyperparameters (training folds only)
    for f in range(NF):
        tr = fold != f
        for meth in ["A1", "A2"]:
            c = choice[(f, meth)]; np.save(os.path.join(CACHE, f"w_{meth}_f{f}.npy"), solve_ridge(G, b, cst, tr, c["lg"], c["lt"], meth))
        c = choice[(f, "A3")]; mdl = hgb_fit(F, T, Wr, tr[rows_of], c["cfg"], c["stage"])
        with open(os.path.join(CACHE, f"hgb_outer_f{f}.pkl"), "wb") as fh: pickle.dump(mdl, fh)
        print(f"outer refit fold {f} done ({time.time() - t0:.0f}s)", flush=True)
    print("inner done")


# ======================================================================= test stage (task 1 held-out + task 2)
def hgb_score(model_path, Z, rho, mrow, vf, n_iter=None):
    with open(model_path, "rb") as fh: mdl = pickle.load(fh)
    out = np.empty(len(Z))
    for a in range(0, len(Z), 100000):
        Fa = hgb_feats(Z[a:a + 100000], rho, mrow, vf[a:a + 100000])
        if n_iter is None or n_iter == mdl.n_iter_: out[a:a + 100000] = mdl.predict(Fa)
        else: out[a:a + 100000] = next(p for it, p in enumerate(mdl.staged_predict(Fa)) if it + 1 == n_iter)
    return out


def score_spec(spec, Z, rho, c, mrow, vf):
    """HEADLINE-type score: ('ridge', w PF-vector) or ('hgb', model path, n_iter)"""
    return ridge_predict(spec[1][:, None], Z, rho, c)[:, 0] if spec[0] == "ridge" else hgb_score(spec[1], Z, rho, mrow, vf, spec[2])


def test_task(args):
    i, name, Wf, a3_path, head_spec, inner_specs, rho, c, mrow = args
    Z, y, cap, vf = load_assay(name); Z = Z.astype(float)
    r = np.empty(Wf.shape[1])
    for a in range(0, Wf.shape[1], 64): r[a:a + 64] = spear(ridge_predict(Wf[:, a:a + 64], Z, rho, c), y)
    a3 = spear(hgb_score(a3_path, Z, rho, mrow, vf), y)[0]
    s = score_spec(head_spec, Z, rho, c, mrow, vf); np.save(cpath(name, "s_test"), s)
    for f2, spec in inner_specs.items(): np.save(cpath(name, f"s_f{f2}"), score_spec(spec, Z, rho, c, mrow, vf))
    return dict(i=i, r=r, A3=a3, s_check=spear(s, y)[0])


_GD = {}
def greedy_task(args):
    """greedy forward order on training folds only: in-sample mean per-assay Spearman (1,000 capped rows per training assay)"""
    f, kind, t2head, lg, lt = args
    if not _GD:
        meta = rd(os.path.join(OUT, "folds_and_meta.csv")); _, _, RHO = load_meta(); gz = np.load(os.path.join(CACHE, "grams.npz"))
        E = []
        for i, name in enumerate(meta.DMS_id):
            Z, y, cap, vf = load_assay(name, full=False); sub = np.sort(np.random.default_rng([0, 28, i, 1]).permutation(cap)[:1000])
            E.append((np.asarray(Z[sub], float), y[sub]))
        _GD.update(meta=meta, RHO=RHO, G=gz["G"], b=gz["b"], E=E)
    meta, RHO, G, b, E = _GD["meta"], _GD["RHO"], _GD["G"], _GD["b"], _GD["E"]
    fold = meta.fold.to_numpy(); cst = meta.cst_i.to_numpy(int)
    units = [np.array([j]) for j in range(M)] if kind == "models" else [np.where(FAMOF == k)[0] for k in range(len(FAMS))]
    maxsteps = max(m for m in MS if m < M) if kind == "models" else len(FAMS)
    tr = fold != f; TS = type_sums(G, b, cst, tr); chosen = []; avail = list(range(len(units))); hist = []; trn = np.where(tr)[0]
    while avail and len(chosen) < maxsteps:
        base = [units[u] for u in chosen]
        Wc = np.column_stack([solve_ts(TS, lg, lt, t2head, sub=np.sort(np.concatenate(base + [units[j]]))) for j in avail])
        sc = np.zeros(len(avail))
        for i in trn: sc += spear(ridge_predict(Wc, E[i][0], RHO[i], cst[i]), E[i][1])
        j = avail[int(np.argmax(sc))]; chosen.append(j); avail.remove(j); hist.append(sc.max() / len(trn))
    return chosen, hist


if __name__ == "__main__" and STAGE == "test":
    meta = rd(os.path.join(OUT, "folds_and_meta.csv")); _, SP, RHO = load_meta(); n_as = len(meta); ids = meta.DMS_id.to_numpy()
    fold = meta.fold.to_numpy(); cst = meta.cst_i.to_numpy(int); uni = meta.UniProt_ID.to_numpy()
    with open(os.path.join(OUT, "inner_choice.pkl"), "rb") as fh: ICH = pickle.load(fh)
    choice, head = ICH["choice"], ICH["headline"]; gz = np.load(os.path.join(CACHE, "grams.npz")); G, b = gz["G"], gz["b"]
    assert head in ("A1", "A2", "A3"); print("HEADLINE (from inner CV):", head, flush=True)
    t0 = time.time()
    # ---------------- baselines chosen on training folds
    TB = {f: SP[fold != f].mean(0) for f in range(NF)}; B0J = {f: int(np.argmax(TB[f])) for f in range(NF)}
    B0T = {(f, c): int(np.argmax(SP[(fold != f) & (cst == c)].mean(0))) for f in range(NF) for c in range(len(CST))}
    B5 = {f: np.argsort(-TB[f], kind="stable")[:5] for f in range(NF)}
    def zvec(idx, wt):
        w = np.zeros(PF); w[1 + np.asarray(idx)] = wt; return w
    spec_w = np.zeros(PF); spec_w[1 + M: 1 + 2 * M] = 1.0          # spectral: sum_i rho_hat_i z_i
    # ---------------- task 2 subsets (ridge HEADLINE restricted to m models; hyperparameters = the fold's HEADLINE choice)
    t2head = head if head in ("A1", "A2") else max(("A1", "A2"), key=lambda k: np.mean([choice[(f, k)]["inner"] for f in range(NF)]))
    RSUB = {m: ([np.arange(M)] if m == M else [np.sort(np.random.default_rng([0, 28, m, r]).choice(M, m, replace=False)) for r in range(NRS)]) for m in MS}
    FAMIDX = [np.where(FAMOF == k)[0] for k in range(len(FAMS))]
    GORD, FORD, grows = {}, {}, []
    with Pool(min(WORKERS, 2 * NF)) as pool:
        GR = pool.map(greedy_task, [(f, kind, t2head, choice[(f, t2head)]["lg"], choice[(f, t2head)]["lt"]) for f in range(NF) for kind in ("models", "families")], chunksize=1)
    for f in range(NF):
        (go, gs), (fo, fsc) = GR[2 * f], GR[2 * f + 1]
        GORD[f], FORD[f] = go, fo
        for s_, (j, v) in enumerate(zip(go, gs)): grows.append(dict(fold=f, order="greedy models", step=s_ + 1, added=MODELS[j], family=FAMS[FAMOF[j]], n_models=s_ + 1, train_spearman=v))
        for s_, (j, v) in enumerate(zip(fo, fsc)):
            grows.append(dict(fold=f, order="greedy whole families", step=s_ + 1, added=FAMS[j], family=FAMS[j], n_models=int(sum(len(FAMIDX[u]) for u in fo[:s_ + 1])), train_spearman=v))
        print(f"greedy orders fold {f} done ({time.time() - t0:.0f}s): first 5 = {[MODELS[j] for j in go[:5]]}; families: {[FAMS[j] for j in fo[:3]]}", flush=True)
    pd.DataFrame(grows).to_csv(os.path.join(OUT, "task2_greedy_orders.csv"), index=False)
    NFAM_CUM = {f: [int(sum(len(FAMIDX[u]) for u in FORD[f][:s + 1])) for s in range(len(FAMS))] for f in range(NF)}
    # ---------------- per-fold weight matrices (same column layout in every fold)
    cols, WF = None, {}
    for f in range(NF):
        tr = fold != f; TS = type_sums(G, b, cst, tr); c = choice[(f, t2head)]; cl, ws = [], []
        def add(name_, w): cl.append(name_); ws.append(w)
        add("A1", np.load(os.path.join(CACHE, f"w_A1_f{f}.npy"))); add("A2", np.load(os.path.join(CACHE, f"w_A2_f{f}.npy")))
        add("B5", zvec(B5[f], 0.2)); add("AVG", zvec(np.arange(M), 1.0 / M)); add("SPEC", spec_w)
        for m in MS:
            for r_, s_ in enumerate(RSUB[m]):
                add(f"T2|random|{m}|{r_}|stack", solve_ts(TS, c["lg"], c["lt"], t2head, sub=s_)); add(f"T2|random|{m}|{r_}|avg", zvec(s_, 1.0 / m))
            gsub = np.sort(np.array(GORD[f][:m])) if m < M else np.arange(M)
            add(f"T2|greedy|{m}|0|stack", solve_ts(TS, c["lg"], c["lt"], t2head, sub=gsub)); add(f"T2|greedy|{m}|0|avg", zvec(gsub, 1.0 / len(gsub)))
        for s_ in range(len(FAMS)):
            fsub = np.sort(np.concatenate([FAMIDX[u] for u in FORD[f][:s_ + 1]]))
            add(f"T2|family|{s_ + 1}|0|stack", solve_ts(TS, c["lg"], c["lt"], t2head, sub=fsub)); add(f"T2|family|{s_ + 1}|0|avg", zvec(fsub, 1.0 / len(fsub)))
        WF[f] = np.column_stack(ws); cols = cl if cols is None else cols; assert cols == cl
    print(f"weights built: {len(cols)} columns ({time.time() - t0:.0f}s)", flush=True)
    # ---------------- HEADLINE score specs: test-fold model, plus inner-CV (out-of-protein) models used only for task 3 lambda choice
    INN = {f: inner_assign(fold, uni, f) for f in range(NF)}
    def spec_for(f, inner_g=None):
        c = choice[(f, head)]
        if inner_g is None:
            return ("ridge", np.load(os.path.join(CACHE, f"w_{head}_f{f}.npy"))) if head != "A3" else ("hgb", os.path.join(CACHE, f"hgb_outer_f{f}.pkl"), None)
        if head == "A3": return ("hgb", os.path.join(CACHE, f"hgb_inner_f{f}_g{inner_g}_c{c['ci']}.pkl"), c["stage"])
        trg = (INN[f] >= 0) & (INN[f] != inner_g); return ("ridge", solve_ts(type_sums(G, b, cst, trg), c["lg"], c["lt"], head))
    ISPEC = {(f, g): spec_for(f, g) for f in range(NF) for g in range(NFI)}
    jobs = [(i, ids[i], WF[fold[i]], os.path.join(CACHE, f"hgb_outer_f{fold[i]}.pkl"), spec_for(fold[i]),
             {f2: ISPEC[(f2, INN[f2][i])] for f2 in range(NF) if f2 != fold[i]}, RHO[i], cst[i], meta.iloc[i]) for i in range(n_as)]
    order = np.argsort(-meta.n.to_numpy())  # largest first
    with Pool(WORKERS) as pool: res = pool.map(test_task, [jobs[i] for i in order], chunksize=1)
    res = sorted(res, key=lambda r: r["i"]); RES = pd.DataFrame(np.array([r["r"] for r in res]), columns=cols, index=ids)
    RES["A3"] = [r["A3"] for r in res]; RES["B0"] = [SP[i, B0J[fold[i]]] for i in range(n_as)]; RES["B0t"] = [SP[i, B0T[(fold[i], cst[i])]] for i in range(n_as)]
    s_chk = np.array([r["s_check"] for r in res]); assert np.allclose(s_chk, RES[head].to_numpy(), atol=1e-6), "headline score mismatch"
    for j in range(M): RES[f"single|{MODELS[j]}"] = SP[:, j]
    RES.to_pickle(os.path.join(OUT, "_test_results.pkl"))
    with open(os.path.join(OUT, "_test_aux.pkl"), "wb") as fh:
        pickle.dump(dict(B0J=B0J, B0T=B0T, B5=B5, GORD=GORD, FORD=FORD, NFAM_CUM=NFAM_CUM, RSUB=RSUB, t2head=t2head, WF=WF, cols=cols), fh)
    print(f"test done ({time.time() - t0:.0f}s)", flush=True)


# ======================================================================= fewshot stage (task 3)
NL = len(fs.LAMS); SELCAP = 5000
LAB3 = [f"{l:g}" for l in fs.LAMS] + ["inf"]


def fewshot_task(args):
    """per assay: random and position-blocked splits; B0, B2 (13 lambdas), H1 = s + Z delta (scale 1), H2 = c s + Z delta (c = OLS, clipped >= 0).
    test columns use s from the assay's own test-fold model; 'sel' columns use s from each other outer fold's inner-CV model (lambda choice only)."""
    i, name, fi, b0j = args
    Z, y, cap, vf = load_assay(name); Z = Z.astype(float); n = len(y)
    s_test = np.load(cpath(name, "s_test")); s_sel = {f2: np.load(cpath(name, f"s_f{f2}")) for f2 in range(NF) if f2 != fi}
    blk = dv.blocks(load_mut(name)); out = {"i": i, "n": n}
    for split in ("random", "blocked"):
        for k in KS3[1:]:
            if n < k + 50: continue
            if split == "random": D = [(S, np.setdiff1d(np.arange(n), S)) for S in dv.draws(i, n, k, R3)]
            else:
                bd = None if blk is None else dv.blocked_draws(i, blk, k)
                if bd is None: continue
                D = [(S, np.where(Hm)[0]) for S, Hm in bd]
            te = np.empty((len(D), 2 + NL + 2 * (NL + 1))); sel = {f2: np.empty((len(D), 2 * (NL + 1))) for f2 in s_sel}
            for r, (S, H) in enumerate(D):
                t = fs.blom(y[S]); ZS = Z[S]; W2 = fs.dual_ridge(ZS, t)
                def hcols(s, Hx):
                    sS = s[S]; sc = sS - sS.mean(); den = sc @ sc
                    c = max(0.0, (sc @ (t - t.mean())) / den) if den > 0 else 0.0
                    W1 = fs.dual_ridge(ZS, t - sS); WH2 = fs.dual_ridge(ZS, t - c * sS); ZH = Z[Hx]; sH = s[Hx][:, None]
                    return np.column_stack([sH + ZH @ W1, sH, c * sH + ZH @ WH2, c * sH])
                te[r] = np.r_[spear(Z[H, b0j], y[H]), spear(s_test[H], y[H]), spear(Z[H] @ W2, y[H]), spear(hcols(s_test, H), y[H])]
                Hs = H if len(H) <= SELCAP else np.sort(np.random.default_rng([0, 28, i, k, r]).choice(H, SELCAP, replace=False))
                for f2, s2 in s_sel.items(): sel[f2][r] = spear(hcols(s2, Hs), y[Hs])
            out[(split, k)] = dict(te=te.mean(0), sel={f2: v.mean(0) for f2, v in sel.items()})
    return out


if __name__ == "__main__" and STAGE == "fewshot":
    meta = rd(os.path.join(OUT, "folds_and_meta.csv")); n_as = len(meta); ids = meta.DMS_id.to_numpy(); fold = meta.fold.to_numpy(); prot = meta.prot.to_numpy()
    with open(os.path.join(OUT, "_test_aux.pkl"), "rb") as fh: AUX = pickle.load(fh)
    RES = pd.read_pickle(os.path.join(OUT, "_test_results.pkl"))
    with open(os.path.join(OUT, "inner_choice.pkl"), "rb") as fh: head = pickle.load(fh)["headline"]
    t0 = time.time(); order = np.argsort(-meta.n.to_numpy())
    with Pool(WORKERS) as pool: res = pool.map(fewshot_task, [(i, ids[i], fold[i], AUX["B0J"][fold[i]]) for i in order], chunksize=1)
    res = sorted(res, key=lambda r: r["i"]); print(f"fewshot workers done ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, "_fewshot_raw.pkl"), "wb") as fh: pickle.dump(res, fh)
    # column layout of te: [B0, s, B2 x NL, H1 x NL, H1 inf, H2 x NL, H2 inf]; sel: [H1 x NL, H1 inf, H2 x NL, H2 inf]
    TE_B2 = 2 + np.arange(NL); TE_H1 = 2 + NL + np.arange(NL + 1); TE_H2 = 2 + NL + (NL + 1) + np.arange(NL + 1)
    SE_H1 = np.arange(NL + 1); SE_H2 = NL + 1 + np.arange(NL + 1)
    rows, lam_rows, per_assay = [], [], []
    for split in ("random", "blocked"):
        # k = 0: no labels, all variants (identical for both split types)
        ser = {0: dict(elig=np.arange(n_as), B0=RES.B0.to_numpy(), B2=np.full(n_as, np.nan), H1=RES[head].to_numpy(), H2=RES[head].to_numpy())}
        for k in KS3[1:]:
            elig = np.array([i for i in range(n_as) if (split, k) in res[i]]); fk = fold[elig]
            TE = np.array([res[i][(split, k)]["te"] for i in elig]); s = dict(elig=elig, B0=TE[:, 0])
            for meth, tix, six in [("B2", TE_B2, None), ("H1", TE_H1, SE_H1), ("H2", TE_H2, SE_H2)]:
                v = np.empty(len(elig))
                for f in range(NF):
                    trm = fk != f
                    sc = TE[trm][:, tix].mean(0) if six is None else np.array([res[i][(split, k)]["sel"][f][six] for i in elig[trm]]).mean(0)
                    j = int(np.argmax(sc)); v[fk == f] = TE[fk == f, tix[j]]
                    lam_rows.append(dict(split=split, k=k, method=meth, test_fold=f, lambda_chosen=(LAB3 if six is not None else LAB3[:NL])[j], train_mean_at_choice=sc[j]))
                s[meth] = v
            ser[k] = s
        for k in KS3:
            s = ser[k]; elig = s["elig"]; W = cl_weights(prot[elig], 0)
            for meth in ("B0", "B2", "H1", "H2"):
                v = s[meth]
                if np.isnan(v).all(): continue
                pt, lo, hi = bstat(W, v); row = dict(split=split, k=k, method=meth, n_assays=len(elig), n_proteins=len(np.unique(prot[elig])), mean=pt, lo=lo, hi=hi, mean_ci=fmt(pt, lo, hi))
                for base in ("B0", "B2"):
                    if base == meth or np.isnan(s[base]).all(): continue
                    d_ = bstat(W, v - s[base]); row[f"minus_{base}"] = fmt(*d_, sign=True); row[f"minus_{base}_lo"] = d_[1]; row[f"minus_{base}_pt"] = d_[0]
                rows.append(row)
            for jj, i in enumerate(elig): per_assay.append(dict(split=split, k=k, DMS_id=ids[i], fold=fold[i], **{m: s[m][jj] for m in ("B0", "B2", "H1", "H2")}))
    T3 = pd.DataFrame(rows); T3.to_csv(os.path.join(OUT, "task3_learning_curve.csv"), index=False)
    pd.DataFrame(lam_rows).to_csv(os.path.join(OUT, "task3_lambda_choices.csv"), index=False)
    pd.DataFrame(per_assay).to_csv(os.path.join(OUT, "task3_per_assay.csv"), index=False)
    be = []
    for split in ("random", "blocked"):
        for meth in ("H1", "H2"):
            d = T3[(T3.split == split) & (T3.method == meth)].sort_values("k")
            kb = next((int(r.k) for r in d.itertuples() if r.minus_B0_lo > 0), None)
            kb2 = next((int(r.k) for r in d.itertuples() if isinstance(r.minus_B2, str) and r.minus_B2_lo > 0), None)
            be.append(dict(split=split, method=meth, smallest_k_beats_B0_CI_above_0=kb, smallest_k_beats_B2_CI_above_0=kb2))
    pd.DataFrame(be).to_csv(os.path.join(OUT, "task3_breakeven.csv"), index=False)
    print(T3[["split", "k", "method", "n_assays", "mean_ci", "minus_B0", "minus_B2"]].to_string(index=False)); print(pd.DataFrame(be).to_string(index=False))
    print(f"fewshot done ({time.time() - t0:.0f}s)", flush=True)


# ======================================================================= report stage: tables + figures
if __name__ == "__main__" and STAGE == "report":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False})
    meta = rd(os.path.join(OUT, "folds_and_meta.csv")); _, SP, RHO = load_meta(); n_as = len(meta); fold = meta.fold.to_numpy(); prot = meta.prot.to_numpy()
    cstn = meta.cst.to_numpy(); RES = pd.read_pickle(os.path.join(OUT, "_test_results.pkl"))
    with open(os.path.join(OUT, "_test_aux.pkl"), "rb") as fh: AUX = pickle.load(fh)
    with open(os.path.join(OUT, "inner_choice.pkl"), "rb") as fh: ICH = pickle.load(fh)
    head = ICH["headline"]; W = cl_weights(prot, 0)
    # ------------------------------------------------------------ task 1
    NAMES = {"B0": "B0 best single model (training folds)", "B0t": "B0t best single model per selection type", "B5": "B5 equal-weight top-5 models",
             "AVG": "AVG plain average, 95 models", "SPEC": "spectral weights (label-free)", "A1": "A1 global ridge",
             "A2": "A2 hierarchical ridge (type shift + reliability)", "A3": "A3 HistGradientBoosting"}
    ic = rd(os.path.join(OUT, "task1_headline_choice.csv")).set_index("method").mean_inner_cv_over_5_outer_folds
    t1 = []
    for k, nm in NAMES.items():
        v = RES[k].to_numpy(); pt, lo, hi = bstat(W, v)
        row = dict(method=k, label=nm + (" [HEADLINE]" if k == head else ""), mean=pt, lo=lo, hi=hi, mean_ci=fmt(pt, lo, hi), inner_cv=ic.get(k, np.nan))
        for base in ("B0", "B0t"):
            if base != k:
                d_ = bstat(W, v - RES[base].to_numpy()); row[f"minus_{base}"] = fmt(*d_, sign=True)
                row[f"minus_{base}_pt"], row[f"minus_{base}_lo"], row[f"minus_{base}_hi"] = d_
        t1.append(row)
    T1 = pd.DataFrame(t1); T1.to_csv(os.path.join(OUT, "task1_heldout.csv"), index=False)
    pf = pd.DataFrame({k: RES[k].groupby(fold).mean() for k in NAMES}); pf.index.name = "fold"
    pf["n_assays"] = np.bincount(fold); pf["n_proteins"] = meta.groupby("fold").UniProt_ID.nunique(); pf[f"{head}_minus_B0"] = pf[head] - pf.B0
    pf["B0_model"] = [MODELS[AUX["B0J"][f]] for f in range(NF)]
    pf.to_csv(os.path.join(OUT, "task1_per_fold.csv"))
    pt_rows = []
    for c in CST:
        mk = cstn == c; Wc = cl_weights(prot[mk], 0)
        for k in NAMES:
            v = RES[k].to_numpy()[mk]; p_, lo, hi = bstat(Wc, v); d_ = bstat(Wc, v - RES.B0.to_numpy()[mk]); d2 = bstat(Wc, v - RES.B0t.to_numpy()[mk])
            pt_rows.append(dict(coarse_selection_type=c, n_assays=int(mk.sum()), n_proteins=len(np.unique(prot[mk])), method=k, mean_ci=fmt(p_, lo, hi), mean=p_,
                                minus_B0=fmt(*d_, sign=True), minus_B0_pt=d_[0], minus_B0_lo=d_[1], minus_B0_hi=d_[2], minus_B0t=fmt(*d2, sign=True),
                                B0t_model_by_fold=";".join(MODELS[AUX["B0T"][(f, CST.index(c))]] for f in range(NF)) if k == "B0t" else ""))
    PT = pd.DataFrame(pt_rows); PT.to_csv(os.path.join(OUT, "task1_per_type.csv"), index=False)
    # top weights (normalised to sum |w| = 1 per fold fit, then averaged over the 5 fold fits); A2 effective weight at each model's median rho_hat
    medrho = np.median(RHO, 0); wrows = []
    for meth in ("A1", "A2"):
        E_ = []
        for f in range(NF):
            w = np.load(os.path.join(CACHE, f"w_{meth}_f{f}.npy")); e = w[1:1 + M] + (w[1 + M:1 + 2 * M] * medrho if meth == "A2" else 0); E_.append(e / np.abs(e).sum())
        E_ = np.array(E_); mu = E_.mean(0); top = np.argsort(-np.abs(mu))[:10]
        for r_, j in enumerate(top):
            wrows.append(dict(method=meth, rank=r_ + 1, model=MODELS[j], family=FAMS[FAMOF[j]], weight_mean=mu[j], weight_min=E_[:, j].min(), weight_max=E_[:, j].max(),
                              single_model_mean_spearman=SP[:, j].mean()))
        wrows.append(dict(method=meth, rank=0, model="(share of total |weight| in top 10)", weight_mean=np.abs(mu[top]).sum() / np.abs(mu).sum()))
        wrows.append(dict(method=meth, rank=0, model="(number of negative weights, of 95)", weight_mean=int((mu < 0).sum())))
    WT = pd.DataFrame(wrows); WT.to_csv(os.path.join(OUT, "task1_top_weights.csv"), index=False)
    sh = []
    for f in range(NF):
        w = np.load(os.path.join(CACHE, f"w_A2_f{f}.npy")); g = np.linalg.norm(w[1:1 + M])
        for ci, c in enumerate(CST):
            v = w[P1 + ci * M: P1 + (ci + 1) * M]; top = np.argsort(-np.abs(v))[:3]
            sh.append(dict(fold=f, type=c, shift_norm_over_global_norm=np.linalg.norm(v) / g, reliability_norm_over_global_norm=np.linalg.norm(w[1 + M:1 + 2 * M]) / g,
                           top3_shifted=";".join(f"{MODELS[j]} {v[j] / g:+.3f}" for j in top)))
    pd.DataFrame(sh).to_csv(os.path.join(OUT, "task1_A2_type_shifts.csv"), index=False)
    # figure 1
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    order_ = ["B0", "B0t", "B5", "AVG", "SPEC", "A1", "A2", "A3"]; yy = np.arange(len(order_))[::-1]; T1i = T1.set_index("method")
    for y_, k in zip(yy, order_):
        r = T1i.loc[k]; col = C1 if k == head else (C2 if k in ("A1", "A2", "A3") else INK2)
        ax.errorbar(r["mean"], y_, xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt="o", ms=8, color=col, capsize=3, lw=1.6, mec=BG)
        ax.text(r.hi + 0.003, y_, f"{r['mean']:.4f}", va="center", fontsize=8.5, color=INK)
    b0 = T1i.loc["B0", "mean"]; ax.axvline(b0, color=INK2, lw=1, ls="--")
    ax.set_yticks(yy, [NAMES[k] + ("  [HEADLINE]" if k == head else "") for k in order_], fontsize=8.5); ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("mean held-out Spearman, 216 assays (95% UniProt-clustered CI)")
    ax.set_title("Task 1: zero target labels, blend learned on other proteins", loc="left", fontsize=10)
    ax.plot([], [], "o", color=C1, label="HEADLINE (best inner-CV score)"); ax.plot([], [], "o", color=C2, label="other learned blends")
    ax.plot([], [], "o", color=INK2, label="baselines"); ax.legend(frameon=False, fontsize=8, loc="lower left")
    d_ = PT[PT.method == head].set_index("coarse_selection_type").loc[CST]; yc = np.arange(len(CST))[::-1]
    bx.errorbar(d_.minus_B0_pt, yc, xerr=[d_.minus_B0_pt - d_.minus_B0_lo, d_.minus_B0_hi - d_.minus_B0_pt], fmt="o", ms=8, color=C1, capsize=3, lw=1.6, mec=BG,
                label=f"{head} minus B0")
    d2 = PT[PT.method == "B0t"].set_index("coarse_selection_type").loc[CST]
    bx.errorbar(d2.minus_B0_pt, yc - 0.22, xerr=[d2.minus_B0_pt - d2.minus_B0_lo, d2.minus_B0_hi - d2.minus_B0_pt], fmt="s", ms=6, color=INK2, capsize=3, lw=1.2,
                mec=BG, label="B0t minus B0")
    bx.axvline(0, color=INK2, lw=1); bx.set_yticks(yc, [f"{c} (n={int(d_.loc[c, 'n_assays'])})" for c in CST], fontsize=8.5); bx.grid(axis="x", color=GRID, lw=0.8)
    bx.set_xlabel("paired difference vs B0 (95% UniProt-clustered CI)"); bx.set_xlim(None, max(0.2, d_.minus_B0_hi.max() + 0.06)); bx.legend(frameon=False, fontsize=8, loc="center right")
    bx.set_title("By coarse selection type", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "task1_heldout.png"), dpi=160); plt.close(fig)
    # ------------------------------------------------------------ task 2
    t2 = []; ESM = [("ESM2_8M", 8e6), ("ESM2_35M", 35e6), ("ESM2_150M", 150e6), ("ESM2_650M", 650e6), ("ESM2_3B", 3e9), ("ESM2_15B", 15e9)]
    for mdl, npar in ESM:
        p_, lo, hi = bstat(W, RES[f"single|{mdl}"].to_numpy())
        t2.append(dict(panel="A ESM-2 single model", order="ESM-2", x=npar, n_models="1", kind="single", mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi), model=mdl))
    for kind in ("stack", "avg"):
        for m in MS:
            cc = [c for c in RES.columns if c.startswith(f"T2|random|{m}|") and c.endswith(kind)]; per = RES[cc].to_numpy()
            p_, lo, hi = bstat(W, per.mean(1)); sm = per.mean(0)
            t2.append(dict(panel="B zoo size", order="random subsets (mean of 20)" if m < M else "all 95", x=m, n_models=str(m), kind=kind, mean=p_, lo=lo, hi=hi,
                           mean_ci=fmt(p_, lo, hi), subset_min=sm.min(), subset_max=sm.max()))
            if m < M:
                v = RES[f"T2|greedy|{m}|0|{kind}"].to_numpy(); p_, lo, hi = bstat(W, v)
                t2.append(dict(panel="B zoo size", order="greedy forward (training folds)", x=m, n_models=str(m), kind=kind, mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi)))
        for s_ in range(len(FAMS)):
            v = RES[f"T2|family|{s_ + 1}|0|{kind}"].to_numpy(); p_, lo, hi = bstat(W, v); cnt = np.array([AUX["NFAM_CUM"][f][s_] for f in range(NF)])
            t2.append(dict(panel="B zoo size", order="greedy whole families (training folds)", x=cnt.mean(), n_models=f"{cnt.min()}-{cnt.max()}", families=s_ + 1,
                           kind=kind, mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi)))
    A3P = os.path.join(OUT, "_t2a3_results.pkl")
    if os.path.exists(A3P):  # A3 (HEADLINE) restricted to m models: 5 random subsets per m + the A2 greedy order; m = 95 is A3 itself
        R2 = pd.read_pickle(A3P).loc[RES.index]
        for m in MS:
            if m < M:
                p_, lo, hi = bstat(W, R2[[f"random|{m}|{r}" for r in range(NR_A3)]].to_numpy().mean(1))
                t2.append(dict(panel="B zoo size", order=f"A3: random subsets (mean of {NR_A3})", x=m, n_models=str(m), kind="A3 stack", mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi)))
                p_, lo, hi = bstat(W, R2[f"greedy|{m}|0"].to_numpy())
                t2.append(dict(panel="B zoo size", order="A3: greedy forward (A2 order)", x=m, n_models=str(m), kind="A3 stack", mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi)))
            else:
                p_, lo, hi = bstat(W, RES.A3.to_numpy())
                for o in (f"A3: random subsets (mean of {NR_A3})", "A3: greedy forward (A2 order)"):
                    t2.append(dict(panel="B zoo size", order=o, x=m, n_models=str(m), kind="A3 stack", mean=p_, lo=lo, hi=hi, mean_ci=fmt(p_, lo, hi)))
    T2 = pd.DataFrame(t2); T2.to_csv(os.path.join(OUT, "task2_zoo_size.csv"), index=False)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    a_ = T2[T2.panel.str.startswith("A")]
    ax.fill_between(a_.x, a_.lo, a_.hi, color=C2, alpha=0.15, lw=0); ax.plot(a_.x, a_["mean"], "-o", color=C2, lw=2, ms=7, mec=BG, label="ESM-2, one model")
    for _, r in a_.iterrows(): ax.annotate(r.model.replace("ESM2_", ""), (r.x, r["mean"]), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=INK2)
    for axx in (ax, bx): axx.axhline(b0, color=INK2, lw=1, ls="--"); axx.grid(axis="y", color=GRID, lw=0.8); axx.set_xscale("log")
    ax.text(9e6, b0 + 0.004, f"B0 VenusREM {b0:.3f}", fontsize=8, color=INK2)
    ax.set_xlabel("parameters (log)"); ax.set_ylabel("mean held-out Spearman (95% UniProt-clustered CI)")
    ax.set_title("A. Scaling one model (ESM-2, 8M to 15B)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8, loc="lower right")
    b_ = T2[T2.panel.str.startswith("B")]; all95 = b_[b_.order == "all 95"]
    for order_name, col, mk in [("random subsets", C1, "o"), ("greedy forward", C2, "s"), ("greedy whole families", C3, "D")]:
        for kind, ls in (("stack", "-"), ("avg", ":")):
            d = b_[b_.order.str.startswith(order_name) & (b_.kind == kind)]
            if order_name != "greedy whole families": d = pd.concat([d, all95[all95.kind == kind]])
            d = d.sort_values("x")
            if kind == "stack": bx.fill_between(d.x, d.lo, d.hi, color=col, alpha=0.12, lw=0)
            bx.plot(d.x, d["mean"], ls=ls, marker=mk, color=col, lw=1.4 if kind == "stack" else 1.2, ms=4, mec=BG, alpha=0.9,
                    label=f"{order_name}: {AUX['t2head']} stack" if kind == "stack" else f"{order_name}: equal-weight average")
    for order_name, col, mk in [(f"A3: random subsets (mean of {NR_A3})", C1, "o"), ("A3: greedy forward (A2 order)", C2, "s")]:
        d = b_[b_.order == order_name].sort_values("x")
        if len(d): bx.plot(d.x, d["mean"], ls="-", marker=mk, color=col, lw=2.6, ms=8, mec=INK, mew=0.8, label=f"{order_name} [HEADLINE]")
    bx.set_xlabel("models in the blend (log); families plotted at mean model count over folds")
    bx.set_title(f"B. Growing the zoo (A3 HEADLINE and {AUX['t2head']} ridge restricted to m models)", loc="left", fontsize=10)
    bx.legend(frameon=False, fontsize=7, loc="lower right")
    bx.set_xticks(MS, [str(m) for m in MS]); bx.minorticks_off()
    fig.tight_layout(); fig.savefig(os.path.join(PL, "task2_zoo_vs_params.png"), dpi=160); plt.close(fig)
    print(T1[["label", "mean_ci", "minus_B0", "minus_B0t", "inner_cv"]].to_string(index=False))
    print(pf.round(4).to_string()); print(PT[PT.method.isin([head, "B0", "B0t"])][["coarse_selection_type", "n_assays", "method", "mean_ci", "minus_B0"]].to_string(index=False))
    print(WT.to_string(index=False)); print(T2[["panel", "order", "n_models", "kind", "mean_ci"]].to_string(index=False))
    # ------------------------------------------------------------ task 3 (only once the fewshot stage has run)
    if os.path.exists(os.path.join(OUT, "task3_learning_curve.csv")):
        T3 = rd(os.path.join(OUT, "task3_learning_curve.csv")); PA = rd(os.path.join(OUT, "task3_per_assay.csv")); g0 = []
        with open(os.path.join(OUT, "_fewshot_raw.pkl"), "rb") as fh: FR = pickle.load(fh)
        for (split, k), d in PA[PA.k > 0].groupby(["split", "k"]):
            ii = meta.reset_index().set_index("DMS_id").loc[d.DMS_id, "index"].to_numpy(); pr = prot[ii]; Wk = cl_weights(pr, 0)
            base = np.array([FR[i][(split, k)]["te"][1] for i in ii])   # HEADLINE score alone on the SAME held-out variants (mean over draws)
            for meth in ("H1", "H2"):
                pt_, lo_, hi_ = bstat(Wk, d[meth].to_numpy() - base)
                g0.append(dict(split=split, k=k, method=meth, n_assays=len(d), headline_alone_same_variants=base.mean(), gain_over_headline_alone=fmt(pt_, lo_, hi_, sign=True), pt=pt_, lo=lo_, hi=hi_, ci_above_0=lo_ > 0))
        G0 = pd.DataFrame(g0); G0.to_csv(os.path.join(OUT, "task3_gain_over_k0.csv"), index=False); print(G0.to_string(index=False))
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
        STY = {"H1": (C1, "o", f"{head} score + ridge on residual (scale 1)"), "H2": (C2, "s", f"{head} score + ridge (OLS scale, clipped >= 0)"),
               "B2": (C4, "^", "B2 ridge on 95 z-scores (target labels only)"), "B0": (INK2, "", "B0 VenusREM")}
        for axx, split in zip(axs, ("random", "blocked")):
            for meth, (col, mk, lab) in STY.items():
                d = T3[(T3.split == split) & (T3.method == meth)].sort_values("k")
                if meth == "B0": axx.plot(d.k, d["mean"], color=col, lw=1.4, ls="--", label=lab); continue
                axx.fill_between(d.k, d.lo, d.hi, color=col, alpha=0.13, lw=0); axx.plot(d.k, d["mean"], color=col, marker=mk, lw=2, ms=6, mec=BG, label=lab)
            axx.set_xticks(KS3); axx.set_xlabel("labeled variants on the target protein (k)"); axx.grid(axis="y", color=GRID, lw=0.8)
            na = T3[(T3.split == split) & (T3.method == "H1")].set_index("k").n_assays
            axx.set_title(f"{'Random' if split == 'random' else 'Position-blocked (script 26)'} splits (assays: {na.get(4)} at k=4, {na.get(96)} at k=96)", loc="left", fontsize=10)
        axs[0].set_ylabel("mean held-out Spearman (95% UniProt-clustered CI)"); axs[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(PL, "task3_labels_on_top.png"), dpi=160); plt.close(fig)
    # ------------------------------------------------------------ extra task 1 checks: paired comparisons, Stability excluded, cross-fold homologs excluded
    rows = []
    for a, b2 in [("A3", "A2"), ("A3", "A1"), ("A2", "A1"), ("A3", "B5"), ("B5", "B0")]:
        rows.append(dict(comparison=f"{a} - {b2}", assays="all 216", diff=fmt(*bstat(W, RES[a].to_numpy() - RES[b2].to_numpy()), sign=True)))
    mk = cstn != "Stability"; Wn = cl_weights(prot[mk], 0)
    for b2 in ("B0", "B0t"): rows.append(dict(comparison=f"A3 - {b2}", assays=f"non-Stability ({mk.sum()})", diff=fmt(*bstat(Wn, RES.A3.to_numpy()[mk] - RES[b2].to_numpy()[mk]), sign=True)))
    rows.append(dict(comparison="assays where A3 > B0", assays="all 216", diff=f"{int(((RES.A3 - RES.B0) > 0).sum())} / 216"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "task1_extra_comparisons.csv"), index=False)
    # proteins with a cross-fold homolog sharing > 20% of 8-mers (UniProt IDs differ, so the hard rule allows them): drop them all and recompute
    seqs = rd(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[meta.DMS_id, "target_seq"].to_numpy()
    useq = dict(zip(meta.UniProt_ID, seqs)); ufold = dict(zip(meta.UniProt_ID, fold)); km = {u: {q[i:i + 8] for i in range(len(q) - 7)} for u, q in useq.items()}
    us = list(km); HOM = set()
    for a_i in range(len(us)):
        for b_i in range(a_i + 1, len(us)):
            a, b2 = us[a_i], us[b_i]
            if ufold[a] != ufold[b2] and len(km[a] & km[b2]) / min(len(km[a]), len(km[b2])) > 0.2: HOM |= {a, b2}
    keep = ~meta.UniProt_ID.isin(HOM).to_numpy(); Wk = cl_weights(prot[keep], 0); rows = []
    for k in ["B0", "B0t", "B5", "A1", "A2", "A3"]:
        v = RES[k].to_numpy()[keep]; r = dict(method=k, n_assays=int(keep.sum()), proteins_dropped=";".join(sorted(HOM)), mean=fmt(*bstat(Wk, v)))
        for b2 in ("B0", "B0t"):
            if b2 != k: r[f"minus_{b2}"] = fmt(*bstat(Wk, v - RES[b2].to_numpy()[keep]), sign=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "task1_homolog_sensitivity.csv"), index=False)
    print("report done")


# ======================================================================= t2a3 stage: task 2 panel B with A3 itself (reduced: 5 random subsets per m + the ridge greedy order)


def hgb_sub_fit(F, T, Wr, tr_rows, S, cfg, n_iter):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    cols = np.concatenate([S, M + np.asarray(S), 2 * M + np.arange(9)]); cat = np.zeros(len(cols), bool); cat[2 * len(S) + np.array([0, 1, 4, 5])] = True
    mdl = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.1, max_iter=n_iter, l2_regularization=1.0, early_stopping=False,
                                        categorical_features=cat, random_state=0, **cfg)
    ww = Wr[tr_rows]
    with threadpool_limits(limits=HGB_THREADS, user_api="openmp"): mdl.fit(F[tr_rows][:, cols], T[tr_rows], sample_weight=ww / ww.mean())
    return mdl, cols


if __name__ == "__main__" and STAGE == "t2a3":
    from threadpoolctl import threadpool_limits
    meta = rd(os.path.join(OUT, "folds_and_meta.csv")); _, SP, RHO = load_meta(); n_as = len(meta); ids = meta.DMS_id.to_numpy(); fold = meta.fold.to_numpy()
    with open(os.path.join(OUT, "inner_choice.pkl"), "rb") as fh: choice = pickle.load(fh)["choice"]
    with open(os.path.join(OUT, "_test_aux.pkl"), "rb") as fh: AUX = pickle.load(fh)
    t0 = time.time(); D = load_capped(meta, RHO); rows_of = np.repeat(np.arange(n_as), [len(d["t"]) for d in D])
    F = np.vstack([hgb_feats(d["Z"], RHO[i], meta.iloc[i], d["vf"]) for i, d in enumerate(D)]); T = np.concatenate([d["t"] for d in D]); Wr = 1.0 / np.bincount(rows_of)[rows_of]
    del D
    out = {}
    for f in range(NF):
        c = choice[(f, "A3")]; trr = (fold != f)[rows_of]; te = np.where(fold == f)[0]
        subs = [(f"random|{m}|{r}", RSUB_m) for m in MS if m < M for r, RSUB_m in enumerate(AUX["RSUB"][m][:NR_A3])]
        subs += [(f"greedy|{m}|0", np.sort(np.array(AUX["GORD"][f][:m]))) for m in MS if m < M]
        TF = {}
        for i in te:
            Z, y, cap, vf = load_assay(ids[i]); TF[i] = (hgb_feats(Z.astype(float), RHO[i], meta.iloc[i], vf), y)
        for key, S in subs:
            t1 = time.time(); mdl, cols = hgb_sub_fit(F, T, Wr, trr, S, c["cfg"], c["stage"])
            for i in te:
                with threadpool_limits(limits=HGB_THREADS, user_api="openmp"): p = mdl.predict(TF[i][0][:, cols])
                out[(ids[i], key)] = spear(p, TF[i][1])[0]
            print(f"fold {f} {key}: {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    R2 = pd.Series(out).unstack(); R2.to_pickle(os.path.join(OUT, "_t2a3_results.pkl")); print("t2a3 done", flush=True)

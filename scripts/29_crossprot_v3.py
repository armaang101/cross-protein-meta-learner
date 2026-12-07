"""IMLO v3: protect and explain the cross-protein result. Reuses scripts/28_crossprot_stack.py read-only (its cache and v2 outputs).
Usage: py -3.13 -P 29_crossprot_v3.py <proteingym_dir> <stage>      stages, in order: study | ladder | report
Groups for study-held-out CV = connected components of (study, UniProt): every study and every UniProt ID stays on one side of every split.
Writes results/crossprot_v3/ only (fitted models in $CROSSPROT_CACHE/v3).
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
import importlib.util, pickle, time, re
import numpy as np, pandas as pd
from multiprocessing import Pool

ROOT = sys.argv[1]; STAGE = sys.argv[2] if len(sys.argv) > 2 else "report"
sys.argv = [sys.argv[0], ROOT, "lib"]
_sp = importlib.util.spec_from_file_location("crossprot28", os.path.join(ROOT, "scripts", "28_crossprot_stack.py"))
x = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(x)
OUT = os.path.join(ROOT, "results", "crossprot_v3"); V2 = x.OUT
M, MODELS, FAMS, FAMOF, NF = x.M, x.MODELS, x.FAMS, x.FAMOF, x.NF
NIN = 3
ZC, RC = np.arange(M), M + np.arange(M)
METAC, VARC = 2 * M + np.arange(4), 2 * M + 4 + np.arange(5)     # [cst, taxon, log10 Neff/L, log10 length], [wt aa, mut aa, BLOSUM62, rel. position, n mutations]
# information ladder (project family map, script 13)
SEQ_FAMS = ["ESM-1", "ESM-2", "ESM3/ESM-C", "ProGen2", "ProGen3", "RITA", "xTrimoPGLM", "CARP", "UniRep", "Wavenet", "ProtGPT2", "VESPA"]
MSA_FAMS = ["MSA alignment-based", "MSA Transformer", "PoET", "Tranception/TranceptEVE"]
STRUCT_FAMS = ["ProSST", "SaProt", "ProtSSN", "S2F/S3F", "VenusREM", "ESCOTT", "RSALOR"]   # + ESM-IF1 (single model of the inverse-folding family)
fam_models = lambda fams: [j for j in range(M) if FAMS[FAMOF[j]] in fams]
LADDER = {"a ESM-2 (6 sizes)": [MODELS.index(m) for m in x.FAMILIES["ESM-2"]],
          "b all sequence-only PLMs": fam_models(SEQ_FAMS)}
LADDER["c b + MSA-based"] = sorted(LADDER["b all sequence-only PLMs"] + fam_models(MSA_FAMS))
LADDER["d c + structure-aware / inverse folding"] = sorted(LADDER["c b + MSA-based"] + fam_models(STRUCT_FAMS) + [MODELS.index("ESM-IF1")])
LADDER["e all 95"] = list(range(M))
ABL = {"scores only (z + rho_hat)": np.r_[ZC, RC], "scores + meta": np.r_[ZC, RC, METAC], "scores + variant": np.r_[ZC, RC, VARC],
       "variant + meta only (no model scores)": np.r_[METAC, VARC], "full A3 (v2)": np.r_[ZC, RC, METAC, VARC]}


def study_of(dms):
    g = re.findall(r"_([A-Za-z][A-Za-z\-']*)_((?:19|20)\d{2})(?=_|$)", dms); return f"{g[-1][0]}_{g[-1][1]}"


def components(studies, unis):
    par = {}
    def f(a):
        while par.setdefault(a, a) != a: a = par[a]
        return a
    for s, u in zip(studies, unis): par[f("S:" + s)] = f("U:" + u)
    return pd.factorize(np.array([f("S:" + s) for s in studies]))[0]


# ======================================================================= shared machinery
class Data:
    def __init__(self):
        self.meta = x.rd(os.path.join(V2, "folds_and_meta.csv")); _, self.SP, self.RHO = x.load_meta(); self.n = len(self.meta)
        self.cst = self.meta.cst_i.to_numpy(int); self.uni = self.meta.UniProt_ID.to_numpy(); self.prot = self.meta.prot.to_numpy()
        self.study = self.meta.DMS_id.map(study_of).to_numpy(); self.grp = components(self.study, self.uni)
        gz = np.load(os.path.join(x.CACHE, "grams.npz")); self.G, self.b = gz["G"], gz["b"]
        self.D = x.load_capped(self.meta, self.RHO); ln = [len(d["t"]) for d in self.D]
        self.rows_of = np.repeat(np.arange(self.n), ln); self.starts = np.r_[0, np.cumsum(ln)]
        self.F = np.vstack([x.hgb_feats(d["Z"], self.RHO[i], self.meta.iloc[i], d["vf"]) for i, d in enumerate(self.D)])
        self.T = np.concatenate([d["t"] for d in self.D]); self.Wr = 1.0 / np.bincount(self.rows_of)[self.rows_of]


def ridge_cv(S, tr, inn, kind, sub):
    grid = [(lg, np.inf) for lg in x.LG] if kind == "A1" else [(lg, lt) for lg in x.LG for lt in x.LT]
    sc = np.full((S.n, len(grid)), np.nan)
    for g in range(NIN):
        trg = tr & (inn >= 0) & (inn != g); TS = x.type_sums(S.G, S.b, S.cst, trg)
        W = np.column_stack([x.solve_ts(TS, lg, lt, kind, sub) for lg, lt in grid])
        for i in np.where(inn == g)[0]: sc[i] = x.spear(x.ridge_predict(W, S.D[i]["Z"], S.RHO[i], S.cst[i]), S.D[i]["y"])
    m = sc[tr].mean(0); j = int(np.argmax(m))
    w = x.solve_ts(x.type_sums(S.G, S.b, S.cst, tr), grid[j][0], grid[j][1], kind, sub)
    return w, dict(lg=grid[j][0], lt=grid[j][1], inner=m[j])


def hgb_fit_cols(S, rows, cols, cfg, n_iter):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    mdl = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.1, max_iter=n_iter, l2_regularization=1.0, early_stopping=False,
                                        categorical_features=np.isin(cols, x.NCAT), random_state=0, **cfg)
    ww = S.Wr[rows]
    with threadpool_limits(limits=x.HGB_THREADS, user_api="openmp"): mdl.fit(S.F[rows][:, cols], S.T[rows], sample_weight=ww / ww.mean())
    return mdl


def hgb_predict(mdl, F):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=x.HGB_THREADS, user_api="openmp"): return mdl.predict(F)


def hgb_cv(S, tr, inn, cols):
    sc = np.full((S.n, len(x.HGB_GRID), len(x.HGB_STAGES)), np.nan)
    for g in range(NIN):
        trr = (tr & (inn >= 0) & (inn != g))[S.rows_of]; teg = np.where(inn == g)[0]
        ter = np.concatenate([np.arange(S.starts[i], S.starts[i + 1]) for i in teg]); off = np.r_[0, np.cumsum([S.starts[i + 1] - S.starts[i] for i in teg])]
        for ci, cfg in enumerate(x.HGB_GRID):
            mdl = hgb_fit_cols(S, trr, cols, cfg, max(x.HGB_STAGES))
            for it, p in enumerate(mdl.staged_predict(S.F[ter][:, cols])):
                if it + 1 in x.HGB_STAGES:
                    si = x.HGB_STAGES.index(it + 1)
                    for q, i in enumerate(teg): sc[i, ci, si] = x.spear(p[off[q]:off[q + 1]], S.D[i]["y"])[0]
    m = sc[tr].mean(0); ci, si = np.unravel_index(int(np.argmax(m)), m.shape)
    return dict(cfg=x.HGB_GRID[ci], stage=x.HGB_STAGES[si], inner=m[ci, si])


def run_split(S, tag, tr, te, inner_groups, seed, ridge_specs, hgb_specs):
    """ridge_specs: [(name, kind, sub)], inner CV each. hgb_specs: [(name, cols, fixed choice dict or None -> inner CV)]. Returns per-test-assay frame."""
    t0 = time.time(); inn = np.full(S.n, -1); inn[tr] = x.grouped_folds(inner_groups[tr], NIN, seed)
    assert not (set(S.uni[tr]) & set(S.uni[te])), "UniProt on both sides"
    W, models, ch = {}, {}, []
    for name, kind, sub in ridge_specs:
        W[name], c = ridge_cv(S, tr, inn, kind, sub); ch.append(dict(split=tag, method=name, **c))
    for name, cols, fixed in hgb_specs:
        c = fixed if fixed is not None else hgb_cv(S, tr, inn, cols)
        models[name] = (hgb_fit_cols(S, tr[S.rows_of], cols, c["cfg"], c["stage"]), cols)
        ch.append(dict(split=tag, method=name, lg=np.nan, lt=np.nan, inner=c.get("inner", np.nan), cfg=str(c["cfg"]), stage=c["stage"], fixed=fixed is not None))
    b0j = int(np.argmax(S.SP[tr].mean(0))); rows = []
    for i in np.where(te)[0]:
        Z, y, cap, vf = x.load_assay(S.meta.DMS_id[i]); Z = Z.astype(float); r = dict(split=tag, DMS_id=S.meta.DMS_id[i], B0=S.SP[i, b0j], B0_model=MODELS[b0j])
        for name, w in W.items(): r[name] = x.spear(x.ridge_predict(w[:, None], Z, S.RHO[i], S.cst[i])[:, 0], y)[0]
        if models:
            Ff = x.hgb_feats(Z, S.RHO[i], S.meta.iloc[i], vf)
            for name, (mdl, cols) in models.items(): r[name] = x.spear(hgb_predict(mdl, Ff[:, cols]), y)[0]
        rows.append(r)
    print(f"[{tag}] train {tr.sum()} / test {te.sum()} assays, {time.time() - t0:.0f}s; " + "; ".join(f"{c['method']} inner={c['inner']:.4f}" for c in ch), flush=True)
    return pd.DataFrame(rows), ch


# ======================================================================= stage: study-held-out CV + Tsuboyama splits
if __name__ == "__main__" and STAGE == "study":
    os.makedirs(OUT, exist_ok=True); S = Data(); t0 = time.time()
    sfold = x.grouped_folds(S.grp, NF, 0); tsub = S.study == "Tsuboyama_2023"; assert tsub.sum() == 64
    pd.DataFrame({"DMS_id": S.meta.DMS_id, "study": S.study, "group": S.grp, "UniProt_ID": S.uni, "cst": S.meta.cst, "study_fold": sfold}).to_csv(os.path.join(OUT, "study_folds.csv"), index=False)
    print("study folds: assays", np.bincount(sfold).tolist(), "groups", [len(set(S.grp[sfold == f])) for f in range(NF)], "studies", [len(set(S.study[sfold == f])) for f in range(NF)], flush=True)
    full = np.r_[ZC, RC, METAC, VARC]; RS = [("A1", "A1", None), ("A2", "A2", None)]; HS = [("A3", full, None)]
    res, ch = [], []
    for f in range(NF):
        r, c = run_split(S, f"study_fold{f}", sfold != f, sfold == f, S.grp, [0, 29, f], RS, HS); res.append(r); ch += c
    # train without Tsuboyama / test its 64 assays: balancing by assay count puts Tsuboyama (64) alone in one study fold, so that fold IS this split
    ft = int(sfold[tsub][0]); assert ((sfold == ft) == tsub).all()
    r = res[ft].copy(); r["split"] = "train_without_Tsuboyama"; res.append(r); ch += [dict(c_, split="train_without_Tsuboyama (= study_fold%d)" % ft) for c_ in ch if c_["split"] == f"study_fold{ft}"]
    r, c = run_split(S, "train_only_Tsuboyama", tsub, ~tsub, S.uni, [0, 29, 11], RS, HS); res.append(r); ch += c   # one study: inner folds by UniProt
    pd.concat(res).to_csv(os.path.join(OUT, "_study_per_assay.csv"), index=False); pd.DataFrame(ch).to_csv(os.path.join(OUT, "study_choices.csv"), index=False)
    print(f"study done ({time.time() - t0:.0f}s)", flush=True)


# ======================================================================= stage: information ladder + A3 ablations (v2 UniProt folds)
if __name__ == "__main__" and STAGE == "ladder":
    os.makedirs(OUT, exist_ok=True); S = Data(); t0 = time.time(); fold = S.meta.fold.to_numpy()
    with open(os.path.join(V2, "inner_choice.pkl"), "rb") as fh: ICH = pickle.load(fh)["choice"]
    res, ch = [], []
    for f in range(NF):
        tr, te = fold != f, fold == f; inn_seed = [0, 28, f]   # same inner folds as script 28
        RS = [(f"A2|{k}", "A2", np.array(v)) for k, v in LADDER.items()]
        fixed = {k: ICH[(f, "A3")][k] for k in ("cfg", "stage")}
        HS = [(f"A3|{k}", np.r_[np.array(v), M + np.array(v), METAC, VARC], fixed) for k, v in LADDER.items() if k != "e all 95"]
        HS += [(f"A3abl|{k}", cols, fixed) for k, cols in ABL.items() if not k.startswith("full")]
        r, c = run_split(S, f"uniprot_fold{f}", tr, te, S.uni, inn_seed, RS, HS); res.append(r); ch += c
    pd.concat(res).to_csv(os.path.join(OUT, "_ladder_per_assay.csv"), index=False); pd.DataFrame(ch).to_csv(os.path.join(OUT, "ladder_choices.csv"), index=False)
    print(f"ladder done ({time.time() - t0:.0f}s)", flush=True)


# ======================================================================= stage: report tables
def corr_with_venus(name):
    Z, y, cap, vf = x.load_assay(name); Z = Z.astype(float); return (Z * Z[:, [MODELS.index("VenusREM")]]).mean(0)   # Pearson (columns are z-scored)


def official_boot(v, meta, W):
    """ProteinGym nested aggregate: mean over assays within (type, UniProt), then over proteins within type, then equal weight over types.
    W: (B, n) clustered-bootstrap assay weights (protein counts); returns point, lo, hi."""
    key = meta.cst + "|" + meta.UniProt_ID; gk, gi = np.unique(key, return_inverse=True); gt = np.array([k.split("|")[0] for k in gk])
    gm = np.bincount(gi, weights=v) / np.bincount(gi); first = np.array([np.where(gi == g)[0][0] for g in range(len(gk))])
    types = np.unique(gt); pt = np.mean([gm[gt == t].mean() for t in types])
    Wg = W[:, first]; bt = np.column_stack([(Wg[:, gt == t] @ gm[gt == t]) / Wg[:, gt == t].sum(1) for t in types])
    ok = ~np.isnan(bt).any(1); b = bt[ok].mean(1); lo, hi = np.percentile(b, [2.5, 97.5]); return pt, lo, hi


if __name__ == "__main__" and STAGE == "report":
    meta = x.rd(os.path.join(V2, "folds_and_meta.csv")); _, SP, RHO = x.load_meta(); n = len(meta); prot = meta.prot.to_numpy()
    RES = pd.read_pickle(os.path.join(V2, "_test_results.pkl")); sf = x.rd(os.path.join(OUT, "study_folds.csv")); grp = sf.group.to_numpy()
    SD = x.rd(os.path.join(OUT, "_study_per_assay.csv")); W_u = x.cl_weights(prot, 0); fmt = x.fmt
    def ci_both(v, mask=None):
        m_ = np.ones(n, bool) if mask is None else mask; a = x.bstat(x.cl_weights(prot[m_], 0), v[m_]); b = x.bstat(x.cl_weights(grp[m_], 0), v[m_]); return a, b
    # ---------------- 1. study-held-out CV
    cv = SD[SD.split.str.startswith("study_fold")].set_index("DMS_id").loc[meta.DMS_id]; rows = []
    for meth in ("B0", "A1", "A2", "A3"):
        v = cv[meth].to_numpy(); u, s = ci_both(v); rows.append(dict(scope="study-held-out 5-fold CV", assays="all 216", method=meth, mean=fmt(*u),
                                                                     uniprot_v2_cv=fmt(*x.bstat(W_u, RES[meth].to_numpy()))))
        if meth != "B0":
            d = v - cv.B0.to_numpy(); u, s = ci_both(d); rows[-1].update(minus_B0_uniprot_clustered=fmt(*u, sign=True), minus_B0_study_clustered=fmt(*s, sign=True),
                                                                      v2_minus_B0=fmt(*x.bstat(W_u, RES[meth].to_numpy() - RES.B0.to_numpy()), sign=True))
    for c in x.CST:
        mk = (meta.cst == c).to_numpy()
        for meth in ("A1", "A2", "A3"):
            d = cv[meth].to_numpy() - cv.B0.to_numpy(); u, s = ci_both(d, mk); v2d = RES[meth].to_numpy() - RES.B0.to_numpy()
            rows.append(dict(scope="study-held-out 5-fold CV", assays=f"{c} ({mk.sum()})", method=meth, mean=f"{cv[meth].to_numpy()[mk].mean():.4f}",
                             minus_B0_uniprot_clustered=fmt(*u, sign=True), minus_B0_study_clustered=fmt(*s, sign=True), v2_minus_B0=fmt(*x.bstat(x.cl_weights(prot[mk], 0), v2d[mk]), sign=True)))
    for tag, lab in [("train_without_Tsuboyama", "train without Tsuboyama, test its 64 assays"), ("train_only_Tsuboyama", "train only on Tsuboyama, test the other 152")]:
        d_ = SD[SD.split == tag]; ii = meta.reset_index().set_index("DMS_id").loc[d_.DMS_id, "index"].to_numpy(); Wt = x.cl_weights(prot[ii], 0)
        for meth in ("B0", "A1", "A2", "A3"):
            r = dict(scope=lab, assays=f"all test ({len(ii)})", method=meth, mean=fmt(*x.bstat(Wt, d_[meth].to_numpy())), B0_model=d_.B0_model.iloc[0])
            if meth != "B0": r["minus_B0_uniprot_clustered"] = fmt(*x.bstat(Wt, d_[meth].to_numpy() - d_.B0.to_numpy()), sign=True)
            rows.append(r)
        if tag == "train_only_Tsuboyama":
            for c in x.CST:
                mk = (meta.cst.to_numpy()[ii] == c)
                if mk.sum() == 0: continue
                Wc = x.cl_weights(prot[ii][mk], 0)
                for meth in ("A1", "A2", "A3"):
                    rows.append(dict(scope=lab, assays=f"{c} ({mk.sum()})", method=meth, mean=f"{d_[meth].to_numpy()[mk].mean():.4f}",
                                     minus_B0_uniprot_clustered=fmt(*x.bstat(Wc, d_[meth].to_numpy()[mk] - d_.B0.to_numpy()[mk]), sign=True)))
    T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(OUT, "item1_study_heldout.csv"), index=False)
    # ---------------- 2. official aggregation
    rows = []
    for lab, src in [("v2 UniProt folds", RES), ("study-held-out folds", cv)]:
        for meth in ("B0", "A1", "A2", "A3"):
            v = src[meth].to_numpy(); r = dict(cv=lab, method=meth, plain_mean=fmt(*x.bstat(W_u, v)), official_aggregate=fmt(*official_boot(v, meta, W_u)))
            if meth != "B0":
                d = v - src.B0.to_numpy(); r.update(plain_minus_B0=fmt(*x.bstat(W_u, d), sign=True), official_minus_B0=fmt(*official_boot(d, meta, W_u), sign=True))
            rows.append(r)
    T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(OUT, "item2_official_aggregation.csv"), index=False)
    agg_ref = meta.assign(v=RES.B0.to_numpy()).groupby(["cst", "UniProt_ID"]).v.mean().groupby(level=0).mean().mean()
    assert abs(official_boot(RES.B0.to_numpy(), meta, W_u)[0] - agg_ref) < 1e-12
    # ---------------- 3. information ladder + 4. ablations
    LD = x.rd(os.path.join(OUT, "_ladder_per_assay.csv")).set_index("DMS_id").loc[meta.DMS_id]; rows = []
    assert np.allclose(LD["A2|e all 95"].to_numpy(), RES.A2.to_numpy(), atol=1e-6), "ladder rung e does not reproduce v2 A2"
    for k, v in LADDER.items():
        r = dict(rung=k, n_models=len(v), n_families=len(set(FAMOF[v])))
        for meth in ("A2", "A3"):
            col = RES.A3.to_numpy() if (meth == "A3" and k == "e all 95") else LD[f"{meth}|{k}"].to_numpy()
            r[f"{meth}_mean"] = fmt(*x.bstat(W_u, col)); r[f"{meth}_minus_B0"] = fmt(*x.bstat(W_u, col - RES.B0.to_numpy()), sign=True)
        rows.append(r)
    T3 = pd.DataFrame(rows); T3.to_csv(os.path.join(OUT, "item3_information_ladder.csv"), index=False)
    rung_of = {}
    for k, v in LADDER.items():
        for j in v: rung_of.setdefault(j, k[0])
    pd.DataFrame({"model": MODELS, "family": [FAMS[FAMOF[j]] for j in range(M)], "first_rung": [rung_of[j] for j in range(M)],
                  "mean_spearman": SP.mean(0)}).sort_values(["first_rung", "family"]).to_csv(os.path.join(OUT, "item3_ladder_models.csv"), index=False)
    rows = []
    for k in ABL:
        col = RES.A3.to_numpy() if k.startswith("full") else LD[f"A3abl|{k}"].to_numpy()
        rows.append(dict(features=k, n_features=len(ABL[k]), mean=fmt(*x.bstat(W_u, col)), minus_B0=fmt(*x.bstat(W_u, col - RES.B0.to_numpy()), sign=True),
                         minus_full_A3=fmt(*x.bstat(W_u, col - RES.A3.to_numpy()), sign=True) if not k.startswith("full") else ""))
    T4 = pd.DataFrame(rows); T4.to_csv(os.path.join(OUT, "item4_a3_ablations.csv"), index=False)
    # ---------------- 5. A1 weights vs accuracy and correlation with VenusREM
    with Pool(8) as pool: CV = np.array(pool.map(corr_with_venus, list(meta.DMS_id), chunksize=4))
    E_ = []
    for f in range(NF):
        w = np.load(os.path.join(x.CACHE, f"w_A1_f{f}.npy"))[1:1 + M]; E_.append(w / np.abs(w).sum())
    E_ = np.array(E_)
    T5 = pd.DataFrame({"model": MODELS, "family": [FAMS[FAMOF[j]] for j in range(M)], "rho_mean_spearman": SP.mean(0), "mean_corr_with_VenusREM": CV.mean(0),
                       "A1_weight": E_.mean(0), "A1_weight_min_fold": E_.min(0), "A1_weight_max_fold": E_.max(0), "negative_in_all_folds": (E_ < 0).all(0)})
    T5 = T5.sort_values("A1_weight").reset_index(drop=True); T5.to_csv(os.path.join(OUT, "item5_A1_weights.csv"), index=False)
    neg = T5[T5.A1_weight < 0]
    s1 = np.corrcoef(T5.rho_mean_spearman, T5.A1_weight)[0, 1]; s2 = np.corrcoef(T5.mean_corr_with_VenusREM, T5.A1_weight)[0, 1]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    for t in (T1, T2, T3, T4): print(t.to_string(index=False), "\n")
    print(neg.round(4).to_string(index=False)); print(f"negative weights: {len(neg)}/95; Pearson(weight, rho) = {s1:.3f}; Pearson(weight, corr with VenusREM) = {s2:.3f}")
    print("report done")

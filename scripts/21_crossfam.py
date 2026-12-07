"""Crossfam brief, Tasks 0-6 (analysis). Figures are in 22_crossfam_figures.py.

Shared law (per family f, checkpoint size c = non-embedding parameter count):
    k = c / c0_f ;  a = k/(1+k) ;  rho_P = a / sqrt(a^2 + q k^(2 beta) + s)
    rho_S = A_f * (6/pi) * arcsin(rho_P / 2)
Shared: q, beta, s.  Per family: c0_f and multiplicative scale A_f.
A_f is used in the primary model because without it every family has the same ceiling
(rho_P depends on k only, c0_f only shifts curves horizontally); the no-scale variant is reported too.

Parametrisation: lq = log10 q, beta, ls = log10 s, lc0_f = log10 c0_f, A_f.
Fits are least squares on the per-checkpoint mean Spearman (equal weight per checkpoint).
With no per-assay parameters, least squares on per-assay values gives the identical
optimum (sum_ij (y_ij - f_j)^2 = n sum_j (ybar_j - f_j)^2 + const), so the per-assay fit
is the same fit and is not repeated.

Usage: py -3.13 -I 21_crossfam.py <proteingym_dir> [B=2000] [workers=16]
Reads raw/*.csv and results/crossfam/param_counts_raw.json; writes only results/crossfam/.
"""
import sys, os, json, time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, brentq
from multiprocessing import Pool

np.seterr(all="ignore")
root = sys.argv[1] if len(sys.argv) > 1 else "."
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
OUT = os.path.join(root, "results", "crossfam")
N_START = 50        # random starts, every fit on the observed data
N_START_BOOT = 20   # random starts in bootstrap refits, plus a warm start at the full-data optimum
SEED = 0

# ---------------------------------------------------------------- families / checkpoints
FAMS = {
    "ESM-2": [("ESM2_8M", "ESM2 (8M)"), ("ESM2_35M", "ESM2 (35M)"), ("ESM2_150M", "ESM2 (150M)"),
              ("ESM2_650M", "ESM2 (650M)"), ("ESM2_3B", "ESM2 (3B)"), ("ESM2_15B", "ESM2 (15B)")],
    "ProGen2": [("ProGen2_S", "Progen2 S"), ("ProGen2_M", "Progen2 M"), ("ProGen2_Base", "Progen2 Base"),
                ("ProGen2_L", "Progen2 L"), ("ProGen2_XL", "Progen2 XL")],
    "ProGen3": [("ProGen3_112m", "Progen3 112m"), ("ProGen3_219m", "Progen3 219m"), ("ProGen3_339m", "Progen3 339m"),
                ("ProGen3_762m", "Progen3 762m"), ("ProGen3_1B", "Progen3 1B"), ("ProGen3_3B", "Progen3 3B")],
    "RITA": [("RITA_S", "RITA S"), ("RITA_M", "RITA M"), ("RITA_L", "RITA L"), ("RITA_XL", "RITA XL")],
    "CARP": [("CARP_600K", "CARP (600K)"), ("CARP_38M", "CARP (38M)"), ("CARP_76M", "CARP (76M)"), ("CARP_640M", "CARP (640M)")],
    "Tranception-noR": [("Tranception_S", "Tranception S no retrieval"), ("Tranception_M", "Tranception M no retrieval"),
                        ("Tranception_L", "Tranception L no retrieval")],
}
FAMLIST = list(FAMS); F = len(FAMLIST)
META_FAM = {  # from original papers (see report, blockers for what was not re-verified)
    "ESM-2": ("masked", "transformer", "UniRef50 (UR50/D 2021_04, UniRef90 members sampled)"),
    "ProGen2": ("autoregressive", "transformer", "UniRef90 + BFD30"),
    "ProGen3": ("autoregressive (+GLM infilling)", "sparse MoE transformer (top-2 of 8 experts)", "PPA-1 (3.4B proteins)"),
    "RITA": ("autoregressive", "transformer", "UniRef100"),
    "CARP": ("masked", "dilated CNN (ByteNet)", "UniRef50"),
    "Tranception-noR": ("autoregressive", "transformer (+depthwise-conv heads)", "UniRef100"),
}
CK = [c for f in FAMLIST for c, _ in FAMS[f]]
COL = [col for f in FAMLIST for _, col in FAMS[f]]
FIDX = np.array([i for i, f in enumerate(FAMLIST) for _ in FAMS[f]])
J = len(CK)

raw = json.load(open(os.path.join(OUT, "param_counts_raw.json")))
C_NONEMB = np.array([raw[c]["non_embedding"] for c in CK], float)
C_ACTIVE = np.array([raw[c].get("non_embedding_active", raw[c]["non_embedding"]) for c in CK], float)

sp = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv")).set_index("DMS ID")
meta = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[sp.index]
Y = sp[COL].to_numpy(float); IDS = sp.index.to_numpy(); n = len(Y)
assert n == 217 and not np.isnan(Y).any()
NEFF = meta.MSA_Neff_L.to_numpy(float)
KEEP = NEFF > 0; YD = Y[KEEP]; ND = NEFF[KEEP]; IDS_D = IDS[KEEP]          # 216 assays for depth
QL = np.asarray(pd.qcut(ND, 4, labels=False)); QIDX = [np.where(QL == q)[0] for q in range(4)]

SS = np.random.SeedSequence(SEED).spawn(8)
IDX = np.random.default_rng(SS[0]).integers(0, n, size=(B, n))       # assay bootstrap, 217 assays
BMEAN = Y[IDX].mean(1)                                                 # B x J


# ---------------------------------------------------------------- model
def S(rp): return (6 / np.pi) * np.arcsin(np.clip(rp, -2, 2) / 2)


def core(lnk, lq, beta, ls):
    k = np.exp(lnk); a = k / (1 + k)
    Q = np.exp(np.log(10) * lq + 2 * beta * lnk)
    return a / np.sqrt(a * a + Q + 10.0 ** ls)


class Spec:
    """which parameters are free.  q_free=False -> q = 0 (no peak).
    scale: "none" (A_f = 1), "free" (A_f free; degenerate with s, see report),
           "gm" (A_f free subject to geometric mean of A_f = 1; primary)."""
    def __init__(self, fams, q_free=True, scale="gm", fixed_qb=None):
        self.fams = list(fams); self.q_free = q_free; self.scale = scale; self.fixed_qb = fixed_qb
        nf = len(self.fams)
        names = (["lq", "beta"] if (q_free and fixed_qb is None) else []) + ["ls"] + ["lc0:" + f for f in self.fams]
        if scale == "free": names += ["A:" + f for f in self.fams]
        if scale == "gm": names += ["lnA:" + f for f in self.fams[:-1]]
        self.names = names
        lo = {"lq": -12, "beta": 0.0, "ls": -4, "lc0": 2, "A": 0.2, "lnA": -1.6}
        hi = {"lq": 3, "beta": 3.0, "ls": 3, "lc0": 16, "A": 5, "lnA": 1.6}
        ilo = {"lq": -6, "beta": 0.0, "ls": -2, "lc0": 5, "A": 0.6, "lnA": -0.4}
        ihi = {"lq": 1, "beta": 2.0, "ls": 1, "lc0": 11, "A": 1.6, "lnA": 0.4}
        key = lambda nm: nm.split(":")[0]
        self.lo = np.array([lo[key(nm)] for nm in names], float); self.hi = np.array([hi[key(nm)] for nm in names], float)
        self.ilo = np.array([ilo[key(nm)] for nm in names], float); self.ihi = np.array([ihi[key(nm)] for nm in names], float)

    def unpack(self, th):
        i = 0
        if self.q_free and self.fixed_qb is None: lq, beta = th[0], th[1]; i = 2
        elif self.fixed_qb is not None: lq, beta = self.fixed_qb
        else: lq, beta = -np.inf, 0.0
        ls = th[i]; i += 1
        nf = len(self.fams); lc0 = th[i:i + nf]; i += nf
        if self.scale == "free": A = th[i:i + nf]
        elif self.scale == "gm": la = th[i:i + nf - 1]; A = np.exp(np.r_[la, -la.sum()])
        else: A = np.ones(nf)
        return lq, beta, ls, lc0, A

    def predict(self, th, lc, fi, ls_override=None):
        lq, beta, ls, lc0, A = self.unpack(th)
        if ls_override is not None: ls = ls_override
        lnk = np.log(10) * (lc - lc0[fi])
        return A[fi] * S(core(lnk, lq, beta, ls))


def fit(spec, lc, fi, y, seed, n_start=N_START, warm=None):
    rng = np.random.default_rng(seed)
    starts = [rng.uniform(spec.ilo, spec.ihi) for _ in range(n_start)]
    if warm is not None: starts = [np.clip(warm, spec.lo + 1e-9, spec.hi - 1e-9)] + starts
    best, costs = None, []
    for x0 in starts:
        try:
            r = least_squares(lambda th: spec.predict(th, lc, fi) - y, x0, bounds=(spec.lo, spec.hi), method="trf")
        except Exception:
            continue
        costs.append(r.cost)
        if best is None or r.cost < best.cost: best = r
    costs = np.array(costs)
    nwithin = int((costs <= best.cost * 1.001 + 1e-15).sum())
    return best.x, best.cost, nwithin, best.status


def at_bound(spec, th, tol=1e-3):
    return (np.abs(th - spec.lo) < tol) | (np.abs(th - spec.hi) < tol)


def kstar(lq, beta, ls):
    """ln k at the peak of rho_P (root of beta*Q*(1+k) = Q + s); inf if no peak."""
    if not np.isfinite(lq) or beta <= 1e-9 or lq <= -11.99: return np.inf
    def h(lnk):
        lQ = np.log(10) * lq + 2 * beta * lnk
        # beta*Q*(1+k) - Q - s, divided by s for scale
        return np.exp(lQ - np.log(10) * ls) * (beta * (1 + np.exp(lnk)) - 1) - 1
    lo_, hi_ = -40.0, 60.0
    if h(hi_) < 0: return np.inf
    if h(lo_) > 0: return lo_
    return brentq(h, lo_, hi_, xtol=1e-10)


# ---------------------------------------------------------------- helpers
def ci(x, axis=0):
    x = np.asarray(x, float)
    return np.nanpercentile(x, 2.5, axis=axis), np.nanpercentile(x, 97.5, axis=axis)


def fmt(v, lo, hi, d=4): return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


LC = np.log10(C_NONEMB)
FAM_SL = {f: np.where(FIDX == i)[0] for i, f in enumerate(FAMLIST)}
SPEC_A = Spec(FAMLIST, True, "gm")
SPEC_AF = Spec(FAMLIST, True, "free")
SPEC_A0 = Spec(FAMLIST, True, "none")
SPEC_C = Spec(FAMLIST, False, "gm")


def fit_all_models(ymean, seed, lc=LC, warm=None, n_start=N_START):
    """returns dict model -> predicted curve (J,) and params"""
    out = {}
    wa = warm.get("a") if warm else None
    th, cost, nw, st = fit(SPEC_A, lc, FIDX, ymean, seed, n_start, wa); out["a"] = (SPEC_A.predict(th, lc, FIDX), th)
    th0, *_ = fit(SPEC_A0, lc, FIDX, ymean, seed + 1, n_start, warm.get("a0") if warm else None)
    out["a_noscale"] = (SPEC_A0.predict(th0, lc, FIDX), th0)
    thf, *_ = fit(SPEC_AF, lc, FIDX, ymean, seed + 3, n_start, warm.get("af") if warm else None)
    out["a_freeA"] = (SPEC_AF.predict(thf, lc, FIDX), thf)
    thc, *_ = fit(SPEC_C, lc, FIDX, ymean, seed + 2, n_start, warm.get("c") if warm else None)
    out["c"] = (SPEC_C.predict(thc, lc, FIDX), thc)
    pb, pd_, pe = np.zeros(J), np.zeros(J), np.zeros(J); thb = {}
    for i, f in enumerate(FAMLIST):
        sl = FAM_SL[f]; sp1 = Spec([f], True, "free")
        t1, *_ = fit(sp1, lc[sl], np.zeros(len(sl), int), ymean[sl], seed + 10 + i, n_start,
                     warm["b"][f] if warm else None)
        pb[sl] = sp1.predict(t1, lc[sl], np.zeros(len(sl), int)); thb[f] = t1
        co = np.polyfit(lc[sl], ymean[sl], 1); pd_[sl] = np.polyval(co, lc[sl])
        pe[sl] = ymean[sl].mean()
    out["b"] = (pb, thb); out["d"] = (pd_, None); out["e"] = (pe, None)
    return out


NPARAM = {"a": len(SPEC_A.names), "a_noscale": len(SPEC_A0.names), "a_freeA": len(SPEC_AF.names), "b": 5 * F, "c": len(SPEC_C.names),
          "d": 2 * F, "e": F}
MODEL_DESC = {"a": "shared law (q, beta, s shared; c0_f, A_f per family, geometric mean of A_f = 1)",
              "a_noscale": "shared law without A_f (A_f = 1)",
              "a_freeA": "shared law, A_f fully free (A-s degenerate)",
              "b": "per-family independent fits (c0, q, beta, s, A each)",
              "c": "no-memorisation (q = 0; s shared; c0_f, A_f with gm 1)",
              "d": "log-linear per family (A + B log10 c)", "e": "per-family constant"}


# ================================================================ worker functions (bootstrap)
def boot_main(b):
    y = BMEAN[b]
    th, cost, nw, st = fit(SPEC_A, LC, FIDX, y, 10_000 + b, N_START_BOOT, TH_A_FULL)
    return th, np.sqrt(2 * cost / J), nw, st


def lofo_one(ymean, lc, seed, warm=None, n_start=N_START):
    """leave-one-family-out. returns per-family dict with predictions for law (2 variants) and log-linear."""
    res = {}
    for h, fh in enumerate(FAMLIST):
        tr = [f for f in FAMLIST if f != fh]
        sel = np.concatenate([FAM_SL[f] for f in tr])
        fi = np.concatenate([np.full(len(FAM_SL[f]), i) for i, f in enumerate(tr)])
        sp_tr = Spec(tr, True, "gm")
        th, *_ = fit(sp_tr, lc[sel], fi, ymean[sel], seed + 100 * h, n_start,
                     None if warm is None else warm[fh])
        lq, beta, ls, lc0, A = sp_tr.unpack(th)
        slh = FAM_SL[fh]; lch = lc[slh]; yh = ymean[slh]
        two = slh[:2]
        Ah = float(np.exp(np.mean(np.log(A))))
        # variant 1 (primary): only c0_h from the two smallest checkpoints, A_h = geometric mean of training A_f (= 1)
        def pred1(lc0h, lcs):
            return Ah * S(core(np.log(10) * (lcs - lc0h), lq, beta, ls))
        grid = np.linspace(2, 16, 281)
        sse = [((pred1(g, lc[two]) - ymean[two]) ** 2).sum() for g in grid]
        g0 = grid[int(np.argmin(sse))]
        r1 = least_squares(lambda x: pred1(x[0], lc[two]) - ymean[two], [g0], bounds=([2], [16]))
        p_law = pred1(r1.x[0], lch)
        # variant 2: c0_h and A_h from the two smallest checkpoints
        def pred2(x, lcs): return x[1] * S(core(np.log(10) * (lcs - x[0]), lq, beta, ls))
        best2 = None
        for g in grid[::20]:
            r2 = least_squares(lambda x: pred2(x, lc[two]) - ymean[two], [g, Ah], bounds=([2, 0.2], [16, 5]))
            if best2 is None or r2.cost < best2.cost: best2 = r2
        p_law2 = pred2(best2.x, lch)
        co = np.polyfit(lc[two], ymean[two], 1); p_ll = np.polyval(co, lch)
        res[fh] = dict(th=th, lc0=r1.x[0], A=Ah, lc0_v2=best2.x[0], A_v2=best2.x[1],
                       law=p_law, law2=p_law2, ll=p_ll, obs=yh)
    return res


def lofo_metrics(res):
    """pooled RMSE over held-out checkpoints (index >= 2) and direction at largest checkpoint."""
    se = {"law": [], "law2": [], "ll": []}; dirs = {"law": 0, "law2": 0, "ll": 0}; fam_rmse = {}
    for fh, r in res.items():
        o = r["obs"]; act = np.sign(o[-1] - o[-2]); fam_rmse[fh] = {}
        for m in se:
            p = r[m]; e = (p[2:] - o[2:]) ** 2; se[m].extend(e); fam_rmse[fh][m] = np.sqrt(e.mean())
            dirs[m] += int(np.sign(p[-1] - p[-2]) == act)
    return {m: np.sqrt(np.mean(se[m])) for m in se}, dirs, fam_rmse


def boot_lofo(b):
    res = lofo_one(BMEAN[b], LC, 20_000 + b, warm=LOFO_WARM, n_start=N_START_BOOT)
    pooled, dirs, fam = lofo_metrics(res)
    return pooled, dirs, fam, {fh: (r["law"], r["law2"], r["ll"], r["obs"]) for fh, r in res.items()}


# ---------------------------------------------------------------- Task 6 workers


def fit_depth(Yq_means, seed, warm=None, n_start=N_START):
    """Yq_means: 4 x J.  restricted: shared lq, beta, lc0_f, A_f; s per quartile.
    full: independent shared-law fit per quartile.  none: one s for all quartiles."""
    lc4 = np.tile(LC, 4); fi4 = np.tile(FIDX, 4); qi = np.repeat(np.arange(4), J); y4 = Yq_means.ravel()
    base = Spec(FAMLIST, True, "gm")
    names = base.names + ["ls_Q2", "ls_Q3", "ls_Q4"]
    lo = np.r_[base.lo, [-4] * 3]; hi = np.r_[base.hi, [3] * 3]
    ilo = np.r_[base.ilo, [-2] * 3]; ihi = np.r_[base.ihi, [1] * 3]

    def pred_r(th):
        ls_q = np.r_[th[2], th[-3:]]  # ls (Q1) and Q2..Q4
        out = np.empty_like(y4)
        for q in range(4):
            m = qi == q; out[m] = base.predict(th[:-3], lc4[m], fi4[m], ls_override=ls_q[q])
        return out
    rng = np.random.default_rng(seed)
    starts = [rng.uniform(ilo, ihi) for _ in range(n_start)]
    if warm is not None: starts = [np.clip(warm["r"], lo + 1e-9, hi - 1e-9)] + starts
    best = None
    for x0 in starts:
        r = least_squares(lambda th: pred_r(th) - y4, x0, bounds=(lo, hi), method="trf")
        if best is None or r.cost < best.cost: best = r
    th_r = best.x
    pr = pred_r(th_r).reshape(4, J)
    th_f, pf = [], np.zeros((4, J))
    for q in range(4):
        t, *_ = fit(base, LC, FIDX, Yq_means[q], seed + 7 + q, n_start, None if warm is None else warm["f"][q])
        th_f.append(t); pf[q] = base.predict(t, LC, FIDX)
    t0, *_ = fit(base, lc4, fi4, y4, seed + 3, n_start, None if warm is None else warm["n"])
    p0 = base.predict(t0, lc4, fi4).reshape(4, J)
    ls_q = np.r_[th_r[2], th_r[-3:]]
    # per-family depth effect: family's own lc0 and s_Q (4); lq, beta and A_f fixed at restricted-fit values
    fam = {}
    lq, beta, _, _, Ar = base.unpack(th_r[:-3])
    for i, f in enumerate(FAMLIST):
        sl = FAM_SL[f]
        def pf_(x):
            return np.concatenate([Ar[i] * S(core(np.log(10) * (LC[sl] - x[0]), lq, beta, x[1 + q])) for q in range(4)])
        yy = Yq_means[:, sl].ravel()
        rng2 = np.random.default_rng(seed + 50 + i); bf = None
        lo5, hi5 = [2, -4, -4, -4, -4], [16, 3, 3, 3, 3]
        st = [rng2.uniform([5, -2, -2, -2, -2], [11, 1, 1, 1, 1]) for _ in range(max(10, n_start // 2))]
        if warm is not None: st = [warm["fam"][f]] + st
        for x0 in st:
            r = least_squares(lambda x: pf_(x) - yy, np.clip(x0, np.array(lo5) + 1e-9, np.array(hi5) - 1e-9), bounds=(lo5, hi5))
            if bf is None or r.cost < bf.cost: bf = r
        fam[f] = bf.x
    return dict(r=th_r, f=th_f, n=t0, fam=fam, pr=pr, pf=pf, p0=p0, ls_q=ls_q)


def boot_depth(b):
    rng = np.random.default_rng([SEED, 6, b])
    yq = np.stack([YD[rng.choice(QIDX[q], len(QIDX[q]))].mean(0) for q in range(4)])
    r = fit_depth(yq, 30_000 + b, warm=DEPTH_WARM, n_start=N_START_BOOT // 2)
    return r["ls_q"], {f: r["fam"][f][1:] for f in FAMLIST}, \
        np.sqrt(((r["pr"] - yq) ** 2).mean()), np.sqrt(((r["pf"] - yq) ** 2).mean()), np.sqrt(((r["p0"] - yq) ** 2).mean())


# ---------------------------------------------------------------- init for workers
TH_A_FULL = None; LOFO_WARM = None; DEPTH_WARM = None


def init_worker(tha, lw, dw):
    global TH_A_FULL, LOFO_WARM, DEPTH_WARM
    TH_A_FULL, LOFO_WARM, DEPTH_WARM = tha, lw, dw


# ================================================================ main
if __name__ == "__main__":
    t0 = time.time(); log = open(os.path.join(OUT, "21_log.txt"), "w")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")

    # ------------------------------------------------ Task 0: param table
    rows = []
    for f in FAMLIST:
        for ckid, col in FAMS[f]:
            r = raw[ckid]
            note = ""
            if ckid in ("ProGen2_M", "ProGen2_Base"):
                note = ("identical architecture and identical non-embedding count (27 layers, d=1536); Base differs "
                        "in context 2048 vs 1024, LR, steps (ProGen2 Table 1). Treated as a replicate pair at the same c.")
            if f == "ProGen3":
                note = "sparse MoE, 8 experts top-2; used_c = total non-embedding; active count is a sensitivity variant"
            if f == "CARP":
                note = ("no HF checkpoint; counted analytically from ByteNet code. Hyperparameters not verified against "
                        "the paper's Table S1 (not retrievable); they reproduce the published size names to <1%")
            if ckid.startswith("ESM2"):
                note = "excluded: token emb, unused absolute position-embedding tensor (model uses rotary), vocab bias, contact head"
            rows.append(dict(family=f, checkpoint=ckid, score_column=col, used_c=r["non_embedding"],
                             non_embedding_params=r["non_embedding"],
                             non_embedding_active_params=r.get("non_embedding_active", r["non_embedding"]),
                             embedding_and_output_params=r.get("embedding_or_output"),
                             total_trainable_params=r.get("total_trainable"),
                             hf_api_total=r.get("hf_api_total"), source=r["source"], note=note))
    pc = pd.DataFrame(rows); pc.to_csv(os.path.join(OUT, "param_counts.csv"), index=False)
    P("Task0 written", len(pc))

    # ------------------------------------------------ Task 1 (217 assays)
    MEAN = Y.mean(0)
    t1, t1v, best_rows = [], [], []
    for f in FAMLIST:
        sl = FAM_SL[f]; names = [CK[j] for j in sl]
        pairs = [(sl[i], sl[i + 1]) for i in range(len(sl) - 1)]
        if f == "ProGen2":  # M and Base share c: replicate pair. compare each to S and L separately
            s_, m_, b_, l_, x_ = sl
            pairs = [(s_, m_), (s_, b_), (m_, b_), (m_, l_), (b_, l_), (l_, x_)]
        for i, j in pairs:
            d = Y[:, j] - Y[:, i]; bd = BMEAN[:, j] - BMEAN[:, i]; lo, hi = ci(bd)
            t1.append(dict(family=f, step=f"{CK[i]} -> {CK[j]}", n_assays=n, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                           excludes_zero=bool(lo > 0 or hi < 0), share_assays_up=(d > 0).mean()))
        jb = sl[int(np.argmax(MEAN[sl]))]; jl = sl[-1]
        # best fixed (selected on full data) and best re-selected inside each resample
        bfix = BMEAN[:, jb] - BMEAN[:, jl]
        bsel = BMEAN[:, sl].max(1) - BMEAN[:, jl]
        lo, hi = ci(bfix); lo2, hi2 = ci(bsel)
        last = BMEAN[:, sl[-1]] - BMEAN[:, sl[-2]]; llo, lhi = ci(last)
        if f == "ProGen2": last = BMEAN[:, sl[-1]] - BMEAN[:, sl[-2]]  # L -> XL
        gap = MEAN[jb] - MEAN[jl]
        if jb != jl and lo > 0: verdict = "DECLINES"
        elif llo > 0: verdict = "RISING"
        else: verdict = "FLAT"
        share_best_not_largest = float((BMEAN[:, sl].argmax(1) != len(sl) - 1).mean())
        t1v.append(dict(family=f, best_checkpoint=CK[jb], best_mean=MEAN[jb],
                        best_mean_ci=fmt(MEAN[jb], *ci(BMEAN[:, jb])), largest=CK[jl], largest_mean=MEAN[jl],
                        best_minus_largest=gap, bml_ci_lo=lo, bml_ci_hi=hi, bml_reselect_ci_lo=lo2, bml_reselect_ci_hi=hi2,
                        last_step_ci=fmt(MEAN[sl[-1]] - MEAN[sl[-2]], llo, lhi),
                        share_resamples_argmax_not_largest=share_best_not_largest, verdict=verdict))
    t1 = pd.DataFrame(t1); t1v = pd.DataFrame(t1v)
    t1.to_csv(os.path.join(OUT, "task1_adjacent_pairs.csv"), index=False)
    t1v.to_csv(os.path.join(OUT, "task1_verdicts.csv"), index=False)
    jbest = int(np.argmax(MEAN))
    others_decline = [r.family for r in t1v.itertuples() if r.family != "ESM-2" and r.verdict == "DECLINES"]
    esm = t1v[t1v.family == "ESM-2"].iloc[0]
    G1 = bool(esm.bml_ci_lo > 0 and len(others_decline) == 0)
    P("T1", t1v[["family", "best_checkpoint", "best_mean", "best_minus_largest", "bml_ci_lo", "bml_ci_hi", "verdict"]].to_string())
    P("single best model:", CK[jbest], MEAN[jbest], ci(BMEAN[:, jbest]))
    P("G1", G1, "other decliners:", others_decline)

    # ------------------------------------------------ Task 2: ProGen2 narrow landscapes (217 assays)
    pg = FAM_SL["ProGen2"]
    npos = meta.DMS_number_single_mutants.to_numpy() / 19.0
    defs = {
        "N1 singles-only (no multi-mutants; edit distance 1)": (~meta.includes_multiple_mutants.astype(bool)).to_numpy(),
        "N2 few mutated positions (n_single/19 <= median)": npos <= np.median(npos),
    }
    defs["N1 and N2"] = defs[list(defs)[0]] & defs[list(defs)[1]]
    t2 = []
    for dname, mask in defs.items():
        for part, msk in (("narrow", mask), ("complement", ~mask), ("all", np.ones(n, bool))):
            ii = np.where(msk)[0]
            rng = np.random.default_rng([SEED, 2, int(msk.sum()), int(ii[:5].sum())])
            bi = ii[rng.integers(0, len(ii), size=(B, len(ii)))]
            bm = Y[bi][:, :, pg].mean(1); m = Y[ii][:, pg].mean(0)
            row = dict(definition=dname, subset=part, n_assays=len(ii))
            for k_, j in enumerate(pg): row[CK[j]] = fmt(m[k_], *ci(bm[:, k_]))
            row["best"] = CK[pg[int(np.argmax(m))]]
            row["share_resamples_764M_best"] = float(np.isin(bm.argmax(1), [1, 2]).mean())
            for a_, b_ in ((2, 4), (2, 3), (1, 4), (3, 4)):
                d = bm[:, a_] - bm[:, b_]
                row[f"{CK[pg[a_]]}-{CK[pg[b_]]}"] = fmt(m[a_] - m[b_], *ci(d))
            t2.append(row)
        # interaction: (Base - XL)_narrow - (Base - XL)_complement, resampling within each part
        ia, ib = np.where(mask)[0], np.where(~mask)[0]
        rng = np.random.default_rng([SEED, 22, int(mask.sum())])
        da = Y[ia[rng.integers(0, len(ia), (B, len(ia)))]][:, :, [pg[2], pg[4]]].mean(1)
        db = Y[ib[rng.integers(0, len(ib), (B, len(ib)))]][:, :, [pg[2], pg[4]]].mean(1)
        inter = (da[:, 0] - da[:, 1]) - (db[:, 0] - db[:, 1])
        obs = (Y[ia][:, pg[2]] - Y[ia][:, pg[4]]).mean() - (Y[ib][:, pg[2]] - Y[ib][:, pg[4]]).mean()
        t2.append(dict(definition=dname, subset="interaction (Base-XL)narrow - (Base-XL)complement",
                       n_assays=n, best=fmt(obs, *ci(inter))))
    t2 = pd.DataFrame(t2); t2.to_csv(os.path.join(OUT, "task2_progen2_narrow.csv"), index=False)
    P("T2\n", t2.to_string())

    # ------------------------------------------------ Task 3: main fit (217 assays)
    th_a, cost_a, nw_a, st_a = fit(SPEC_A, LC, FIDX, MEAN, 1)
    rmse_a = np.sqrt(2 * cost_a / J)
    P("main fit", dict(zip(SPEC_A.names, np.round(th_a, 4))), "rmse", rmse_a, "starts within 0.1%", nw_a, "status", st_a)
    pool = Pool(WORKERS, initializer=init_worker, initargs=(th_a, None, None))
    bm_out = pool.map(boot_main, range(B), chunksize=20); pool.close(); pool.join()
    BTH = np.array([o[0] for o in bm_out]); BRMSE = np.array([o[1] for o in bm_out])
    BB = np.array([at_bound(SPEC_A, o[0]) for o in bm_out])
    P("boot main done", round(time.time() - t0), "s")
    # c* per family
    lks_full = kstar(th_a[0], th_a[1], th_a[2])
    lks_b = np.array([kstar(t[0], t[1], t[2]) for t in BTH])
    prm = []
    for i, nm in enumerate(SPEC_A.names):
        lo, hi = ci(BTH[:, i])
        prm.append(dict(param=nm, estimate=th_a[i], ci_lo=lo, ci_hi=hi, full_fit_at_bound=bool(at_bound(SPEC_A, th_a)[i]),
                        boot_frac_at_lower=float((np.abs(BTH[:, i] - SPEC_A.lo[i]) < 1e-3).mean()),
                        boot_frac_at_upper=float((np.abs(BTH[:, i] - SPEC_A.hi[i]) < 1e-3).mean())))
    prm.append(dict(param="RMSE (mean curve, 28 pts)", estimate=rmse_a, ci_lo=ci(BRMSE)[0], ci_hi=ci(BRMSE)[1]))
    prm.append(dict(param="share resamples any param at bound", estimate=float(BB.any(1).mean())))
    prm.append(dict(param="share resamples with a peak (q>0,beta>0, finite k*)", estimate=float(np.isfinite(lks_b).mean())))
    prm.append(dict(param="full fit starts within 0.1% of best", estimate=nw_a))
    pd.DataFrame(prm).to_csv(os.path.join(OUT, "task3_shared_fit_params.csv"), index=False)
    pd.DataFrame(BTH, columns=SPEC_A.names).assign(rmse=BRMSE).to_csv(os.path.join(OUT, "task3_bootstrap_draws.csv"), index=False)
    P(pd.DataFrame(prm).to_string())

    # fitted curves for figures
    fullmods = fit_all_models(MEAN, 101)
    curv = pd.DataFrame(dict(family=[FAMLIST[i] for i in FIDX], checkpoint=CK, c=C_NONEMB, log10c=LC, mean=MEAN,
                             ci_lo=ci(BMEAN)[0], ci_hi=ci(BMEAN)[1],
                             log10_k=LC - SPEC_A.unpack(th_a)[3][FIDX]))
    for m_, (p_, _) in fullmods.items(): curv["pred_" + m_] = p_
    curv.to_csv(os.path.join(OUT, "family_curves_obs_pred.csv"), index=False)

    # 5-fold CV over assays
    perm = np.random.default_rng(SS[1]).permutation(n); fold = np.empty(n, int)
    for k_ in range(5): fold[perm[k_::5]] = k_
    models = ["a", "a_noscale", "a_freeA", "b", "c", "d", "e"]
    SE = {m: np.zeros((n, J)) for m in models}; FOLDSE = {m: [] for m in models}; cvp = []
    for k_ in range(5):
        tr, te = fold != k_, fold == k_
        mods = fit_all_models(Y[tr].mean(0), 200 + 10 * k_, warm=None)  # no warm start: full-data optimum saw held-out assays
        for m in models:
            p_ = mods[m][0]; SE[m][te] = (Y[te] - p_) ** 2
            FOLDSE[m].append(((Y[te].mean(0) - p_) ** 2))
        cvp.append(dict(fold=k_, **{f"a:{nm}": v for nm, v in zip(SPEC_A.names, mods["a"][1])}))
    pd.DataFrame(cvp).to_csv(os.path.join(OUT, "task3_cv_fold_params.csv"), index=False)
    pa = SE["a"].mean(1)  # per-assay MSE
    cvr = []
    IDXc = np.random.default_rng(SS[2]).integers(0, n, size=(B, n))
    rm = {m: np.sqrt(SE[m].mean()) for m in models}
    brm = {m: np.sqrt(SE[m].mean(1)[IDXc].mean(1)) for m in models}
    for m in models:
        lo, hi = ci(brm[m]); fm = np.sqrt(np.mean(FOLDSE[m]))
        cvr.append(dict(model=m, description=MODEL_DESC[m], n_params=NPARAM[m], heldout_rmse_per_assay=rm[m],
                        ci_lo=lo, ci_hi=hi, heldout_rmse_fold_mean_curve=fm, n_assays=n))
    for m in ["a_noscale", "a_freeA", "b", "c", "d", "e"]:
        d = brm["a"] - brm[m]; lo, hi = ci(d)
        cvr.append(dict(model=f"a - {m}", description="paired difference in held-out RMSE (negative = shared law better)",
                        heldout_rmse_per_assay=rm["a"] - rm[m], ci_lo=lo, ci_hi=hi,
                        share_resamples_a_better=float((d < 0).mean()),
                        share_assays_a_better=float((SE["a"].mean(1) < SE[m].mean(1)).mean()),
                        heldout_rmse_fold_mean_curve=np.sqrt(np.mean(FOLDSE["a"])) - np.sqrt(np.mean(FOLDSE[m]))))
    cvr = pd.DataFrame(cvr); cvr.to_csv(os.path.join(OUT, "task3_cv.csv"), index=False)
    P(cvr.to_string())
    g = cvr.set_index("model")
    beats_c = g.loc["a - c", "ci_hi"] < 0; beats_d = g.loc["a - d", "ci_hi"] < 0
    vs_b = g.loc["a - b"]
    # "not meaningfully worse than (b)": a - b CI includes zero or lies below it (a not significantly worse)
    G2 = bool(beats_c and beats_d and vs_b.ci_lo <= 0)
    P("G2 components: beats c", beats_c, "beats d", beats_d, "a-b", vs_b.heldout_rmse_per_assay, vs_b.ci_lo, vs_b.ci_hi)

    # sensitivity: parameter counts
    sens = []
    for lab, cvec in (("x1.0 (main)", C_NONEMB), ("x0.8 all", C_NONEMB * 0.8), ("x1.2 all", C_NONEMB * 1.2),
                      ("ProGen3 active params", C_ACTIVE)):
        t_, c_, *_ = fit(SPEC_A, np.log10(cvec), FIDX, MEAN, 1)
        lk = kstar(t_[0], t_[1], t_[2]); lc0 = SPEC_A.unpack(t_)[3]
        sens.append(dict(variant=lab, rmse=np.sqrt(2 * c_ / J), lq=t_[0], beta=t_[1], ls=t_[2],
                         **{f"log10_cstar:{f}": lc0[i] + lk / np.log(10) for i, f in enumerate(FAMLIST)}))
    rngp = np.random.default_rng(SS[3]); NP = 500
    for r_ in range(NP):
        cvec = C_NONEMB * rngp.uniform(0.8, 1.2, J)
        t_, c_, *_ = fit(SPEC_A, np.log10(cvec), FIDX, MEAN, 5000 + r_, 20, th_a)
        lk = kstar(t_[0], t_[1], t_[2]); lc0 = SPEC_A.unpack(t_)[3]
        sens.append(dict(variant=f"random +/-20% #{r_}", rmse=np.sqrt(2 * c_ / J), lq=t_[0], beta=t_[1], ls=t_[2],
                         **{f"log10_cstar:{f}": lc0[i] + lk / np.log(10) for i, f in enumerate(FAMLIST)}))
    sens = pd.DataFrame(sens); sens.to_csv(os.path.join(OUT, "task0_param_sensitivity.csv"), index=False)
    rs = sens[sens.variant.str.startswith("random")]
    P(sens.head(4).to_string()); P("random perturbation: median/2.5/97.5\n", rs.drop(columns="variant").quantile([.025, .5, .975]).to_string())

    # ------------------------------------------------ Task 4: leave one family out
    lres = lofo_one(MEAN, LC, 7)
    pooled, dirs, famr = lofo_metrics(lres)
    lw = {fh: lres[fh]["th"] for fh in FAMLIST}
    pool = Pool(WORKERS, initializer=init_worker, initargs=(th_a, lw, None))
    lb = pool.map(boot_lofo, range(B), chunksize=20); pool.close(); pool.join()
    P("boot lofo done", round(time.time() - t0), "s")
    bp = {m: np.array([o[0][m] for o in lb]) for m in ("law", "law2", "ll")}
    t4 = []
    for fh in FAMLIST:
        r = lres[fh]; sl = FAM_SL[fh]
        for k_, j in enumerate(sl):
            bpred = np.array([[o[3][fh][0][k_], o[3][fh][1][k_], o[3][fh][2][k_]] for o in lb])
            t4.append(dict(family=fh, checkpoint=CK[j], role="fit (2 smallest)" if k_ < 2 else "held out",
                           actual=fmt(MEAN[j], *ci(BMEAN[:, j])), law=fmt(r["law"][k_], *ci(bpred[:, 0])),
                           law_c0_and_A=fmt(r["law2"][k_], *ci(bpred[:, 1])), loglinear=fmt(r["ll"][k_], *ci(bpred[:, 2])),
                           actual_v=MEAN[j], law_v=r["law"][k_], law2_v=r["law2"][k_], ll_v=r["ll"][k_]))
    t4 = pd.DataFrame(t4); t4.to_csv(os.path.join(OUT, "task4_lofo_predictions.csv"), index=False)
    t4s = []
    for fh in FAMLIST:
        r = lres[fh]; o = r["obs"]
        row = dict(family=fh, n_heldout=len(o) - 2, actual_last_step=np.sign(o[-1] - o[-2]),
                   lc0_fit_two_smallest=r["lc0"], A_assumed=r["A"])
        for m in ("law", "law2", "ll"):
            bf = np.array([x[2][fh][m] for x in lb]); row[f"rmse_{m}"] = fmt(famr[fh][m], *ci(bf))
            row[f"dir_ok_{m}"] = bool(np.sign(r[m][-1] - r[m][-2]) == np.sign(o[-1] - o[-2]))
        t4s.append(row)
    for m in ("law", "law2", "ll"):
        t4s.append(dict(family=f"POOLED {m}", n_heldout=int(sum(len(lres[f]['obs']) - 2 for f in FAMLIST)),
                        **{f"rmse_{m}": fmt(pooled[m], *ci(bp[m]))}, **{f"dir_ok_{m}": f"{dirs[m]}/6"}))
    for m in ("law", "law2"):
        d = bp[m] - bp["ll"]; lo, hi = ci(d)
        t4s.append(dict(family=f"DIFF {m} - loglinear", **{f"rmse_{m}": fmt(pooled[m] - pooled["ll"], lo, hi)},
                        share_resamples_law_better=float((d < 0).mean())))
    t4s = pd.DataFrame(t4s); t4s.to_csv(os.path.join(OUT, "task4_lofo_summary.csv"), index=False)
    d = bp["law"] - bp["ll"]; G3 = bool(ci(d)[1] < 0)
    P(t4s.to_string()); P("G3", G3, pooled, dirs)

    # ------------------------------------------------ Task 5: peaks
    lc0f = SPEC_A.unpack(th_a)[3]; lc0b = np.array([SPEC_A.unpack(t)[3] for t in BTH])
    Ab = np.array([SPEC_A.unpack(t)[4] for t in BTH])
    t5 = []
    for i, f in enumerate(FAMLIST):
        sl = FAM_SL[f]; lo_c, hi_c = LC[sl].min(), LC[sl].max()
        cs = lc0f[i] + lks_full / np.log(10); csb = lc0b[:, i] + lks_b / np.log(10)
        fin = np.isfinite(csb)
        blo, bhi = (np.percentile(np.where(fin, csb, np.inf), [2.5, 97.5]))
        loc = "inside trained range" if lo_c <= cs <= hi_c else ("BEYOND largest checkpoint (EXTRAPOLATION)" if cs > hi_c else "below smallest checkpoint (EXTRAPOLATION)")
        t5.append(dict(family=f, objective=META_FAM[f][0], architecture=META_FAM[f][1], corpus=META_FAM[f][2],
                       log10_c0=lc0f[i], log10_c0_ci=fmt(lc0f[i], *ci(lc0b[:, i]), 2), A=SPEC_A.unpack(th_a)[4][i],
                       A_ci=fmt(SPEC_A.unpack(th_a)[4][i], *ci(Ab[:, i]), 3),
                       log10_cstar=cs, log10_cstar_ci_lo=blo, log10_cstar_ci_hi=bhi,
                       cstar=10 ** cs, trained_range=f"{10**lo_c:.3g}-{10**hi_c:.3g}", location=loc,
                       share_resamples_peak_inside=float(((csb >= lo_c) & (csb <= hi_c)).mean()),
                       share_resamples_peak_beyond=float((~fin | (csb > hi_c)).mean()),
                       share_resamples_no_peak=float((~fin).mean())))
    t5 = pd.DataFrame(t5); t5["c0_rank_small_to_large"] = t5.log10_c0.rank().astype(int)
    t5.to_csv(os.path.join(OUT, "task5_peaks.csv"), index=False)
    P(t5[["family", "log10_c0_ci", "log10_cstar", "log10_cstar_ci_lo", "log10_cstar_ci_hi", "location", "share_resamples_peak_inside"]].to_string())
    P("ln k* =", lks_full)

    # ------------------------------------------------ Task 6: depth (216 assays)
    edges = np.quantile(ND, [0, .25, .5, .75, 1])
    yq = np.stack([YD[QIDX[q]].mean(0) for q in range(4)])
    medN = np.array([np.median(ND[QIDX[q]]) for q in range(4)])
    dr = fit_depth(yq, 11)
    dw = dict(r=dr["r"], f=dr["f"], n=dr["n"], fam=dr["fam"])
    pool = Pool(WORKERS, initializer=init_worker, initargs=(th_a, None, dw))
    db = pool.map(boot_depth, range(B), chunksize=20); pool.close(); pool.join()
    P("boot depth done", round(time.time() - t0), "s")
    bls = np.array([o[0] for o in db]); brr = np.array([o[2] for o in db]); brf = np.array([o[3] for o in db])
    br0 = np.array([o[4] for o in db])
    rr = np.sqrt(((dr["pr"] - yq) ** 2).mean()); rf = np.sqrt(((dr["pf"] - yq) ** 2).mean()); r0 = np.sqrt(((dr["p0"] - yq) ** 2).mean())
    lnN = np.log(medN)
    def eta_of(ls_q): return -np.polyfit(lnN, np.log(10) * np.asarray(ls_q), 1)[0]  # s ~ N^-eta
    t6 = []
    for q in range(4):
        t6.append(dict(item=f"s Q{q+1} (median N={medN[q]:.3g}, n={len(QIDX[q])}, edges {edges[q]:.3g}-{edges[q+1]:.3g})",
                       estimate=10 ** dr["ls_q"][q], ci=fmt(10 ** dr["ls_q"][q], *ci(10 ** bls[:, q]), 4)))
    mono = np.all(np.diff(bls, axis=1) < 0, axis=1)
    etab = np.array([eta_of(x) for x in bls])
    t6 += [dict(item="s strictly decreasing Q1>Q2>Q3>Q4 (full fit)", estimate=bool(np.all(np.diff(dr["ls_q"]) < 0)),
                ci=f"share of resamples monotone: {mono.mean():.3f}"),
           dict(item="eta (OLS of ln s_Q on ln median N)", estimate=eta_of(dr["ls_q"]), ci=fmt(eta_of(dr["ls_q"]), *ci(etab), 3)),
           dict(item="in-sample RMSE restricted (s per quartile; 18 params, 112 pts)", estimate=rr, ci=fmt(rr, *ci(brr))),
           dict(item="in-sample RMSE full (all params per quartile; 60 params)", estimate=rf, ci=fmt(rf, *ci(brf))),
           dict(item="in-sample RMSE none (one s; 15 params)", estimate=r0, ci=fmt(r0, *ci(br0))),
           dict(item="restricted - full", estimate=rr - rf, ci=fmt(rr - rf, *ci(brr - brf))),
           dict(item="restricted - none", estimate=rr - r0, ci=fmt(rr - r0, *ci(brr - br0)))]
    # CV over assays, folds stratified by quartile (seeded), per-assay held-out RMSE
    rngf = np.random.default_rng(SS[4]); foldd = np.empty(len(YD), int)
    for q in range(4):
        pq = rngf.permutation(QIDX[q])
        for k_ in range(5): foldd[pq[k_::5]] = k_
    SEd = {m: np.zeros(YD.shape) for m in ("r", "f", "n")}
    for k_ in range(5):
        tr = foldd != k_
        yq_tr = np.stack([YD[tr & (QL == q)].mean(0) for q in range(4)])
        fr = fit_depth(yq_tr, 400 + k_, warm=None)  # no warm start (leakage)
        for q in range(4):
            te = (foldd == k_) & (QL == q)
            for m, key in (("r", "pr"), ("f", "pf"), ("n", "p0")):
                SEd[m][te] = (YD[te] - fr[key][q]) ** 2
    IDXd = np.random.default_rng(SS[5]).integers(0, len(YD), size=(B, len(YD)))
    cvd = {m: np.sqrt(SEd[m].mean(1)[IDXd].mean(1)) for m in SEd}
    for m, lab in (("r", "restricted"), ("f", "full"), ("n", "none")):
        t6.append(dict(item=f"CV held-out per-assay RMSE {lab}", estimate=np.sqrt(SEd[m].mean()), ci=fmt(np.sqrt(SEd[m].mean()), *ci(cvd[m]))))
    for a_, b_ in (("r", "f"), ("r", "n")):
        dd = cvd[a_] - cvd[b_]
        t6.append(dict(item=f"CV {a_} - {b_}", estimate=np.sqrt(SEd[a_].mean()) - np.sqrt(SEd[b_].mean()),
                       ci=fmt(np.sqrt(SEd[a_].mean()) - np.sqrt(SEd[b_].mean()), *ci(dd)) + f"; share resamples {a_} better {np.mean(dd < 0):.3f}"))
    # per-family depth effect
    for f in FAMLIST:
        lsf = dr["fam"][f][1:]; bf = np.array([o[1][f] for o in db])
        monof = np.all(np.diff(bf, axis=1) < 0, axis=1); etf = np.array([eta_of(x) for x in bf])
        t6.append(dict(item=f"family {f}: s Q1..Q4", estimate=", ".join(f"{10**v:.3g}" for v in lsf),
                       ci=f"eta={fmt(eta_of(lsf), *ci(etf), 3)}; monotone full fit={bool(np.all(np.diff(lsf) < 0))}; share resamples monotone={monof.mean():.3f}"))
    t6 = pd.DataFrame(t6); t6.to_csv(os.path.join(OUT, "task6_depth.csv"), index=False)
    pd.DataFrame(dict(quartile=[1, 2, 3, 4], n=[len(x) for x in QIDX], N_lo=edges[:-1], N_hi=edges[1:], median_N=medN)).to_csv(
        os.path.join(OUT, "task6_quartiles.csv"), index=False)
    P(t6.to_string())

    # ------------------------------------------------ gates
    gates = pd.DataFrame([
        dict(gate="G1", passed=G1, key=f"ESM-2 best({esm.best_checkpoint})-15B = {fmt(esm.best_minus_largest, esm.bml_ci_lo, esm.bml_ci_hi)}; other families declining: {others_decline or 'none'}"),
        dict(gate="G2", passed=G2, key="; ".join(f"{r.model}: {fmt(r.heldout_rmse_per_assay, r.ci_lo, r.ci_hi)}" for r in cvr.itertuples() if r.model.startswith("a - "))),
        dict(gate="G3", passed=G3, key=t4s[t4s.family == "DIFF law - loglinear"].iloc[0]["rmse_law"] + f"; direction correct law {dirs['law']}/6, loglinear {dirs['ll']}/6"),
    ])
    gates.to_csv(os.path.join(OUT, "gates.csv"), index=False); P(gates.to_string())
    P("total", round(time.time() - t0), "s"); log.close()

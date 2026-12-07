"""IMLO v4 (ridge only): 1. ladder confound (is the structure-aware jump just VenusREM?)  2. full-matrix theory weights vs A1.
Usage: CROSSPROT_CACHE=<cache> py -3.13 -P 30_crossprot_v4.py <proteingym_dir>
Imports 29_crossprot_v3.py (and through it 28_crossprot_stack.py) read-only. v2 UniProt folds and v2 inner folds throughout.
Writes results/crossprot_v4/ only.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
import importlib.util, pickle, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from multiprocessing import Pool

ROOT = sys.argv[1]
sys.argv = [sys.argv[0], ROOT, "lib"]
_sp = importlib.util.spec_from_file_location("crossprot29", os.path.join(ROOT, "scripts", "29_crossprot_v3.py"))
v3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(v3)
x = v3.x; M, MODELS, NF = x.M, x.MODELS, x.NF
OUT = os.path.join(ROOT, "results", "crossprot_v4"); V2 = x.OUT; V3 = v3.OUT
VR = MODELS.index("VenusREM")
LAMS = 10.0 ** np.arange(-3, 2.01, 0.5)     # theory-weight ridge grid (C has unit diagonal), 11 values

L = v3.LADDER; C_, D_, E_ = L["c b + MSA-based"], L["d c + structure-aware / inverse folding"], L["e all 95"]
assert VR not in C_ and VR in D_
RUNGS = {"c (as before)": C_, "c + VenusREM only": sorted(C_ + [VR]),
         "d minus VenusREM": [j for j in D_ if j != VR], "e minus VenusREM": [j for j in E_ if j != VR]}


class Light:
    """the parts of v3.Data that ridge-only run_split needs (no HGB features)"""
    def __init__(self):
        self.meta = x.rd(os.path.join(V2, "folds_and_meta.csv")); _, self.SP, self.RHO = x.load_meta(); self.n = len(self.meta)
        self.cst = self.meta.cst_i.to_numpy(int); self.uni = self.meta.UniProt_ID.to_numpy()
        gz = np.load(os.path.join(x.CACHE, "grams.npz")); self.G, self.b = gz["G"], gz["b"]
        self.D = x.load_capped(self.meta, self.RHO)


def corr_task(name):
    Z, y, cap, vf = x.load_assay(name); Z = Z.astype(float); C = Z.T @ Z / len(Z); d = np.sqrt(np.diag(C)); return C / np.outer(d, d)


def heldout_task(args):
    name, w = args
    Z, y, cap, vf = x.load_assay(name); return x.spear(Z.astype(float) @ w, y)[0]


def theory_w(CC, SP, sel, lam): return np.linalg.solve(CC[sel].mean(0) + lam * np.eye(M), SP[sel].mean(0))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = Light(); meta = S.meta; fold = meta.fold.to_numpy(); n = S.n
    prot = meta.prot.to_numpy(); W_u = x.cl_weights(prot, 0); fmt = x.fmt
    RES = pd.read_pickle(os.path.join(V2, "_test_results.pkl")); B0 = RES.B0.to_numpy()
    with open(os.path.join(V2, "inner_choice.pkl"), "rb") as fh: ICH = pickle.load(fh)["choice"]
    print(f"loaded ({time.time() - t0:.0f}s)", flush=True)

    # ================= 1. ladder confound: A2, same folds and inner tuning as v3 item 3
    res, ch = [], []
    for f in range(NF):
        RS = [(f"A2|{k}", "A2", np.array(v)) for k, v in RUNGS.items()]
        r, c = v3.run_split(S, f"uniprot_fold{f}", fold != f, fold == f, S.uni, [0, 28, f], RS, []); res.append(r); ch += c
    LD4 = pd.concat(res).set_index("DMS_id").loc[meta.DMS_id]; LD4.to_csv(os.path.join(OUT, "_ladder_confound_per_assay.csv"))
    pd.DataFrame(ch).to_csv(os.path.join(OUT, "ladder_confound_choices.csv"), index=False)
    assert (LD4.B0_model == "VenusREM").all() and np.allclose(LD4.B0.to_numpy(), B0)
    LD3 = x.rd(os.path.join(V3, "_ladder_per_assay.csv")).set_index("DMS_id").loc[meta.DMS_id]
    dc = np.abs(LD4["A2|c (as before)"].to_numpy() - LD3["A2|c b + MSA-based"].to_numpy()).max()
    print(f"rung c reproduces v3: max |diff| = {dc:.2e}", flush=True); assert dc < 1e-6
    col = {"c (as before)": LD4["A2|c (as before)"], "c + VenusREM only": LD4["A2|c + VenusREM only"],
           "d (v3)": LD3["A2|d c + structure-aware / inverse folding"], "d minus VenusREM": LD4["A2|d minus VenusREM"],
           "e (v3, = v2 A2)": RES.A2, "e minus VenusREM": LD4["A2|e minus VenusREM"]}
    nmod = {"c (as before)": len(C_), "c + VenusREM only": len(C_) + 1, "d (v3)": len(D_), "d minus VenusREM": len(D_) - 1, "e (v3, = v2 A2)": M, "e minus VenusREM": M - 1}
    rows = [dict(rung=k, n_models=nmod[k], A2=fmt(*x.bstat(W_u, v.to_numpy())), A2_minus_B0=fmt(*x.bstat(W_u, v.to_numpy() - B0), sign=True)) for k, v in col.items()]
    T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(OUT, "item1_ladder_confound.csv"), index=False)
    cont = [("c + VenusREM only", "c (as before)"), ("d minus VenusREM", "c (as before)"), ("d (v3)", "c + VenusREM only"),
            ("d (v3)", "d minus VenusREM"), ("e (v3, = v2 A2)", "e minus VenusREM")]
    T1b = pd.DataFrame([dict(contrast=f"{a} - {b}", diff=fmt(*x.bstat(W_u, col[a].to_numpy() - col[b].to_numpy()), sign=True)) for a, b in cont])
    T1b.to_csv(os.path.join(OUT, "item1_ladder_contrasts.csv"), index=False)
    print(f"item 1 done ({time.time() - t0:.0f}s)", flush=True)

    # ================= 2. full-matrix theory weights w = (C + lam I)^-1 rho, lam by inner CV on training assays only
    with Pool(8) as pool: CC = np.array(pool.map(corr_task, list(meta.DMS_id), chunksize=4))
    assert np.allclose(np.diagonal(CC, axis1=1, axis2=2), 1)
    print(f"correlation matrices ({time.time() - t0:.0f}s)", flush=True)
    WT, rows, lrows = {}, [], []
    for f in range(NF):
        tr = fold != f; inn = x.inner_assign(fold, S.uni, f); sc = np.full((n, len(LAMS)), np.nan)
        for g in range(x.NFI):
            trg = (inn >= 0) & (inn != g); Wg = np.column_stack([theory_w(CC, S.SP, trg, lam) for lam in LAMS])
            for i in np.where(inn == g)[0]: sc[i] = x.spear(S.D[i]["Z"] @ Wg, S.D[i]["y"])
        m = sc[tr].mean(0); j = int(np.argmax(m)); lam = LAMS[j]; w = theory_w(CC, S.SP, tr, lam); WT[f] = w
        a1 = np.load(os.path.join(x.CACHE, f"w_A1_f{f}.npy"))[1:1 + M]; lg = ICH[(f, "A1")]["lg"]; ntr = int(tr.sum())
        w_match = theory_w(CC, S.SP, tr, lg / ntr)     # A1's penalty on the per-assay scale (A1 sums Grams over training assays)
        rows.append(dict(fold=f, lam=lam, inner_cv=m[j], A1_lg=lg, A1_lg_per_assay=lg / ntr,
                         spearman_vs_A1=spearmanr(w, a1)[0], pearson_vs_A1=np.corrcoef(w, a1)[0, 1], sign_agreement=np.mean(np.sign(w) == np.sign(a1)),
                         n_neg_theory=int((w < 0).sum()), n_neg_A1=int((a1 < 0).sum()),
                         matched_lam_spearman_vs_A1=spearmanr(w_match, a1)[0], matched_lam_sign_agreement=np.mean(np.sign(w_match) == np.sign(a1))))
        for jj, lm in enumerate(LAMS):
            wl = theory_w(CC, S.SP, tr, lm)
            lrows.append(dict(fold=f, lam=lm, inner_cv=m[jj], spearman_vs_A1=spearmanr(wl, a1)[0], sign_agreement=np.mean(np.sign(wl) == np.sign(a1)), n_neg=int((wl < 0).sum())))
        print(f"fold {f}: lam={lam:g} inner={m[j]:.4f} rank corr vs A1={rows[-1]['spearman_vs_A1']:.3f} sign agree={rows[-1]['sign_agreement']:.3f}", flush=True)
    T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(OUT, "item2_theory_vs_A1_per_fold.csv"), index=False)
    pd.DataFrame(lrows).to_csv(os.path.join(OUT, "item2_lambda_grid_train_only.csv"), index=False)
    with Pool(8) as pool: TH = np.array(pool.map(heldout_task, [(meta.DMS_id[i], WT[fold[i]]) for i in range(n)], chunksize=4))
    A1 = RES.A1.to_numpy()
    T2h = pd.DataFrame([dict(method="B0 (VenusREM)", mean=fmt(*x.bstat(W_u, B0))), dict(method="A1", mean=fmt(*x.bstat(W_u, A1)), minus_B0=fmt(*x.bstat(W_u, A1 - B0), sign=True)),
                        dict(method="w_theory", mean=fmt(*x.bstat(W_u, TH)), minus_B0=fmt(*x.bstat(W_u, TH - B0), sign=True), minus_A1=fmt(*x.bstat(W_u, TH - A1), sign=True))])
    T2h.to_csv(os.path.join(OUT, "item2_heldout.csv"), index=False)
    pd.DataFrame({"DMS_id": meta.DMS_id, "fold": fold, "B0": B0, "A1": A1, "w_theory": TH}).to_csv(os.path.join(OUT, "_theory_per_assay.csv"), index=False)
    E1 = np.array([np.load(os.path.join(x.CACHE, f"w_A1_f{f}.npy"))[1:1 + M] for f in range(NF)]); E1 /= np.abs(E1).sum(1, keepdims=True)
    ET = np.array([WT[f] for f in range(NF)]); ET /= np.abs(ET).sum(1, keepdims=True)
    T2w = pd.DataFrame({"model": MODELS, "family": [x.FAMS[x.FAMOF[j]] for j in range(M)], "rho": S.SP.mean(0), "w_theory": ET.mean(0), "w_A1": E1.mean(0),
                        "theory_neg_all_folds": (ET < 0).all(0), "A1_neg_all_folds": (E1 < 0).all(0)}).sort_values("w_A1")
    T2w.to_csv(os.path.join(OUT, "item2_weights.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    for t in (T1, T1b, T2, T2h): print(t.to_string(index=False), "\n")
    print("fold-mean weights: Spearman", round(spearmanr(T2w.w_theory, T2w.w_A1)[0], 4), "sign agreement", round(np.mean(np.sign(T2w.w_theory) == np.sign(T2w.w_A1)), 4))
    print(T2w.round(4).to_string(index=False))
    print(f"done ({time.time() - t0:.0f}s)")

"""Comp-bio add-on, step 3: does telling the headline blend (A3) which mutated sites are floppy help on unseen proteins?
Bars are in results/compbio/PREREG.md. A3 features, model and fold-chosen hyperparameters are copied from script 28.
Scoring is on script 28's capped rows (<=5000 per assay), the same rows for every condition.
Usage: python 36_compbio_blend.py <cache_dir> <profiles.npz> <outdir> fit|linear|report
Needs: numpy, pandas, scipy, scikit-learn."""
import sys, os, time
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm

CACHE, PROF, OUT, STAGE = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
m = pd.read_csv(f"{CACHE}/meta.csv"); z = np.load(f"{CACHE}/capped.npz"); pr = np.load(PROF, allow_pickle=True)
Z = z["Z"]; y = z["y"]; vf = z["vf"]; assay = z["assay"].astype(int); ptr = z["ptr"]; pos = z["pos"]; RHO = z["RHO"]
MODELS = [str(s) for s in z["models"]]; BIO = pr["BIO"]
NA = len(m); M = Z.shape[1]; N = len(y); NF = 5; B = 2000
idx = [np.where(assay == a)[0] for a in range(NA)]
fold = m.fold.to_numpy(); afold = fold[assay]
T = np.concatenate([norm.ppf((rankdata(y[i]) - 0.375) / (len(i) + 0.25)) for i in idx])     # script 25 'blom'
Wr = 1.0 / np.bincount(assay)[assay]
HP = {0: (63, 1000, 100), 1: (15, 200, 300), 2: (63, 1000, 200), 3: (63, 1000, 200), 4: (63, 1000, 100)}  # results/crossprot/inner_log.txt
COND = ["A3", "BIO", "SHUF"]


def spear(p, t):
    if np.ptp(p) == 0: return 0.0
    return float(np.corrcoef(rankdata(p), rankdata(t))[0, 1])


def shuffled_bio():
    """same 5 features, read from a different protein's sequence at the same relative positions (seed 0)"""
    prots = np.array(sorted(m.UniProt_ID.unique())); rng = np.random.default_rng(0)
    while True:
        perm = rng.permutation(len(prots))
        if not (perm == np.arange(len(prots))).any(): break
    lens = pr["lengths"]; seqs = list(pr["seqs"]); off = np.r_[0, np.cumsum(lens)]
    sidx = {s: k for k, s in enumerate(seqs)}
    first = m.drop_duplicates("UniProt_ID").set_index("UniProt_ID").target_seq
    KD = dict(zip("ARNDCQEGHILKMFPSTWYV", [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2]))
    out = np.zeros_like(BIO)
    for a in range(NA):
        donor = first[prots[perm[np.searchsorted(prots, m.UniProt_ID.iloc[a])]]]; k = sidx[donor]; Ld = len(donor); L = len(m.target_seq.iloc[a])
        d = pr["disorder"][off[k]:off[k + 1]]; p = pr["plddt"][off[k]:off[k + 1]]
        h = np.array([KD.get(c, 0.0) for c in donor]); cs = np.r_[0.0, np.cumsum(h)]
        lo = np.maximum(np.arange(Ld) - 9, 0); hi = np.minimum(np.arange(Ld) + 10, Ld); hw = (cs[hi] - cs[lo]) / (hi - lo)
        tm = float(Ld >= 19 and np.convolve(h, np.ones(19) / 19, "valid").max() > 1.6); frac = float((d >= 0.5).mean())
        for r in idx[a]:
            q = pos[ptr[r]:ptr[r + 1]] - 1; q = np.clip((q / L * Ld).astype(int), 0, Ld - 1)
            out[r] = (d[q].mean(), p[q].mean(), frac, hw[q].mean(), tm)
    return out


def features(cond):
    meta4 = m[["cst_i", "tax_i", "log10_neff_l", "log10_len"]].to_numpy(float)
    F = np.empty((N, 2 * M + 9 + (0 if cond == "A3" else 5)), np.float32)
    F[:, :M] = Z; F[:, M:2 * M] = RHO[assay]; F[:, 2 * M:2 * M + 4] = meta4[assay]; F[:, 2 * M + 4:2 * M + 9] = vf
    if cond == "BIO": F[:, 2 * M + 9:] = BIO
    if cond == "SHUF": F[:, 2 * M + 9:] = shuffled_bio()
    return F


if STAGE == "fit":
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    for f in range(NF):
        for cond in COND:
            fn = f"{OUT}/pred_{cond}_f{f}.npy"
            if os.path.exists(fn): continue
            F = features(cond); leaves, minleaf, iters = HP[f]; tr = afold != f; te = ~tr
            cat = np.zeros(F.shape[1], bool); cat[[2 * M, 2 * M + 1, 2 * M + 4, 2 * M + 5]] = True
            mdl = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.1, max_iter=iters, l2_regularization=1.0,
                                                early_stopping=False, categorical_features=cat, random_state=0,
                                                max_leaf_nodes=leaves, min_samples_leaf=minleaf)
            w = Wr[tr]; mdl.fit(F[tr], T[tr], sample_weight=w / w.mean())
            np.save(fn, mdl.predict(F[te]).astype(np.float64)); del F, mdl
            s = [spear(np.load(fn)[np.searchsorted(np.where(te)[0], idx[a])], y[idx[a]]) for a in np.where(fold == f)[0]]
            print(f"fold {f} {cond}: held-out mean {np.mean(s):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    print("fit done")

if STAGE == "linear":
    # ridge on [1, z] vs ridge on [1, z, floppy, z*floppy]; penalties by inner UniProt-grouped folds (3), rows weighted 1/n_cap
    LG = 10.0 ** np.arange(0, 3.01, 0.5); LS = [1.0, 10.0, 100.0, 1000.0, np.inf]
    fl = (BIO[:, 0] >= 0.5).astype(float)
    P = 1 + M; Q = 1 + M
    G = np.empty((NA, P + Q, P + Q)); b = np.empty((NA, P + Q))
    for a in range(NA):
        i = idx[a]; X0 = np.column_stack([np.ones(len(i)), Z[i].astype(float)]); X = np.column_stack([X0, X0 * fl[i, None]])
        G[a] = X.T @ X / len(i); b[a] = X.T @ T[i] / len(i)

    def solve(sel, lg, ls):
        Gs = G[sel].sum(0); bs = b[sel].sum(0)
        if np.isinf(ls):
            w = np.zeros(P + Q); w[:P] = np.linalg.solve(Gs[:P, :P] + np.diag(np.r_[1e-8, np.full(M, lg)]), bs[:P]); return w
        pen = np.r_[1e-8, np.full(M, lg), ls, np.full(M, ls)]
        return np.linalg.solve(Gs + np.diag(pen), bs)

    def score(w, a):
        i = idx[a]; X0 = np.column_stack([np.ones(len(i)), Z[i].astype(float)])
        return spear(X0 @ w[:P] + (X0 @ w[P:]) * fl[i], y[i])

    res = np.full((NA, 2), np.nan); chosen = []; shift = []
    for f in range(NF):
        tr = np.where(fold != f)[0]; up = np.unique(m.UniProt_ID.to_numpy()[tr]); g = np.random.default_rng([0, 36, f]).permutation(len(up)) % 3
        inner = np.array([g[np.searchsorted(up, u)] for u in m.UniProt_ID.to_numpy()[tr]])
        grids = {0: [(lg, np.inf) for lg in LG], 1: [(lg, ls) for lg in LG for ls in LS]}
        for k, grid in grids.items():
            sc = np.zeros(len(grid))
            for h in range(3):
                for j, (lg, ls) in enumerate(grid):
                    w = solve(tr[inner != h], lg, ls); sc[j] += sum(score(w, a) for a in tr[inner == h])
            lg, ls = grid[int(np.argmax(sc))]; w = solve(tr, lg, ls); chosen.append((f, "plain" if k == 0 else "with floppy", lg, ls))
            for a in np.where(fold == f)[0]: res[a, k] = score(w, a)
            if k == 1: shift.append(w[P + 1:])
        print("fold", f, "done", flush=True)
    pd.DataFrame(dict(DMS_id=m.DMS_id, UniProt_ID=m.UniProt_ID, ridge=res[:, 0], ridge_floppy=res[:, 1])).to_csv(f"{OUT}/linear_per_assay.csv", index=False)
    pd.DataFrame(chosen, columns=["fold", "model", "lambda", "lambda_shift"]).to_csv(f"{OUT}/linear_choices.csv", index=False)
    pd.DataFrame(dict(model=MODELS, weight_shift_at_floppy=np.mean(shift, 0))).sort_values("weight_shift_at_floppy").to_csv(f"{OUT}/linear_floppy_shifts.csv", index=False)
    print(pd.DataFrame(chosen, columns=["fold", "model", "lambda", "lambda_shift"]).to_string(index=False))

if STAGE in ("linear", "report"):
    up = m.UniProt_ID.to_numpy(); uu, inv = np.unique(up, return_inverse=True)
    dr = np.random.default_rng(0).integers(0, len(uu), (B, len(uu)))
    cnt = np.zeros((B, len(uu))); np.add.at(cnt, (np.repeat(np.arange(B), len(uu)), dr.ravel()), 1); W = cnt[:, inv]
    fl = BIO[:, 0] >= 0.5; frac = np.array([fl[i].mean() for i in idx])

    def line(name, d, sel):
        Ws = W[:, sel]; ok = Ws.sum(1) > 0; bs = (Ws[ok] @ d[sel]) / Ws[ok].sum(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(contrast=name, assays=int(sel.sum()), mean_diff=d[sel].mean(), lo=lo, hi=hi, wins=int((d[sel] > 0).sum()))

    sets = {"all assays": np.ones(NA, bool), "floppy assays (>=30%)": frac >= 0.3,
            "floppy assays without TADBP": (frac >= 0.3) & ~m.DMS_id.str.startswith("TADBP").to_numpy(),
            "all without TADBP": ~m.DMS_id.str.startswith("TADBP").to_numpy()}

if STAGE == "linear":
    L = pd.read_csv(f"{OUT}/linear_per_assay.csv"); d = (L.ridge_floppy - L.ridge).to_numpy()
    out = pd.DataFrame([line(f"ridge+floppy - ridge | {k}", d, s) for k, s in sets.items()])
    out.to_csv(f"{OUT}/linear_contrasts.csv", index=False)
    print("ridge mean", L.ridge.mean().round(4), "| ridge+floppy mean", L.ridge_floppy.mean().round(4)); print(out.round(4).to_string(index=False))

if STAGE == "report":
    P = {}
    for c in COND:
        p = np.empty(N)
        for f in range(NF): p[afold == f] = np.load(f"{OUT}/pred_{c}_f{f}.npy")
        P[c] = p
    S = {c: np.array([spear(P[c][i], y[i]) for i in idx]) for c in COND}
    vi = MODELS.index("VenusREM"); S["VenusREM"] = np.array([spear(Z[i, vi], y[i]) for i in idx])
    per = pd.DataFrame(dict(DMS_id=m.DMS_id, UniProt_ID=up, frac_floppy=frac, **S)); per.to_csv(f"{OUT}/per_assay.csv", index=False)
    rows = []
    for k, s in sets.items():
        rows.append(line(f"A3+BIO - A3 | {k}", S["BIO"] - S["A3"], s))
        rows.append(line(f"A3+BIO - A3+SHUF | {k}", S["BIO"] - S["SHUF"], s))
        rows.append(line(f"A3+SHUF - A3 | {k}", S["SHUF"] - S["A3"], s))
    con = pd.DataFrame(rows); con.to_csv(f"{OUT}/contrasts.csv", index=False)
    print({c: round(float(v.mean()), 4) for c, v in S.items()}); print(con.round(4).to_string(index=False))
    r1 = con.iloc[0]; r2 = con.iloc[1]
    p1 = bool(r1.mean_diff >= 0.005 and r1.lo > 0); p2 = bool(r2.lo > 0)
    print(f"P1 (gain >= .005 and CI above 0): {'PASS' if p1 else 'FAIL'}   P2 (beats fake labels): {'PASS' if p2 else 'FAIL'}")
    # description: floppy vs folded sites inside the same assay
    both = [a for a in range(NA) if fl[idx[a]].sum() >= 30 and (~fl[idx[a]]).sum() >= 30]
    fam = {"ESM-2": [k for k, s in enumerate(MODELS) if s.startswith("ESM2_")], "ProSST (structure)": [k for k, s in enumerate(MODELS) if s.startswith("ProSST")],
           "ProtSSN (structure)": [k for k, s in enumerate(MODELS) if s.startswith("ProtSSN")], "MSA: EVE/GEMME": [k for k, s in enumerate(MODELS) if s.startswith("EVE_") or s == "GEMME"],
           "Tranception/TranceptEVE": [k for k, s in enumerate(MODELS) if s.startswith("Trancept")]}
    cols = {"VenusREM": [Z[:, vi]], "plain average of 95": [Z.mean(1)], **{k: [Z[:, j] for j in v] for k, v in fam.items()}, "A3": [P["A3"]], "A3+BIO": [P["BIO"]]}
    rows = []
    for name, vs in cols.items():
        v = np.array([[np.mean([spear(s[idx[a]][g], y[idx[a]][g]) for s in vs]) for g in (~fl[idx[a]], fl[idx[a]])] for a in both])
        Wb = W[:, both]; ok = Wb.sum(1) > 0; bs = (Wb[ok] @ (v[:, 0] - v[:, 1])) / Wb[ok].sum(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(scorer=name, assays=len(both), folded=v[:, 0].mean(), floppy=v[:, 1].mean(), drop=(v[:, 0] - v[:, 1]).mean(), lo=lo, hi=hi))
    des = pd.DataFrame(rows); des.to_csv(f"{OUT}/floppy_vs_folded.csv", index=False); print(des.round(4).to_string(index=False))
    spread = np.array([[y[idx[a]][~fl[idx[a]]].std(), y[idx[a]][fl[idx[a]]].std()] for a in both])
    print("spread of lab scores (floppy / folded), median ratio:", round(float(np.median(spread[:, 1] / np.maximum(spread[:, 0], 1e-12))), 3))
    t = per[per.DMS_id.str.startswith("TADBP")]; print(t.round(4).to_string(index=False))

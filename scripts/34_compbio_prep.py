"""Comp-bio add-on, step 1: rebuild script 28's capped rows (same rows, same z-scores) plus mutated positions.
Usage: python3 34_compbio_prep.py <proteingym_dir> <workdir> [seconds_budget]   (rerun until it prints ALL DONE)
Then writes results/compbio/_cache/capped.npz and meta.csv. numpy, pandas, scipy only."""
import os, sys, time, importlib.util, zipfile, gc
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
ROOT, WD = sys.argv[1], sys.argv[2]; BUDGET = float(sys.argv[3]) if len(sys.argv) > 3 else 150
sys.argv = [sys.argv[0], ROOT, "none"]
sp = importlib.util.spec_from_file_location("s28", os.path.join(ROOT, "scripts", "28_crossprot_stack.py"))
s28 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s28)
fs, lf, M = s28.fs, s28.lf, s28.M
os.makedirs(WD, exist_ok=True); t0 = time.time()
meta, SP, RHO = s28.load_meta()
for i, name in enumerate(meta.DMS_id):
    f = os.path.join(WD, f"{i:03d}.npz")
    if os.path.exists(f): continue
    if time.time() - t0 > BUDGET: print("budget used, done", sum(os.path.exists(os.path.join(WD, f"{k:03d}.npz")) for k in range(216))); sys.exit(0)
    X, y, mm = [], [], []                      # chunked read: the largest CSV is 1.2 GB and this VM has 3 GB
    with zipfile.ZipFile(lf.ZIP).open(name + ".csv") as fh:
        for c in pd.read_csv(fh, usecols=lambda c: c in set(s28.MODELS) | {"mutant", "DMS_score"}, chunksize=40000):
            X.append(c[s28.MODELS].to_numpy(float)); y.append(c.DMS_score.to_numpy(float)); mm += c.mutant.tolist()
    X = np.vstack(X); y = np.concatenate(y); n = len(y)
    Z, ok = lf.zscore(X); del X; assert ok.all()
    cap = np.sort(np.random.default_rng([0, 28, i]).choice(n, min(n, s28.CAP), replace=False))
    muts = [mm[k] for k in cap]
    vf = s28.variant_feats(muts, int(meta.seq_len.iloc[i]))
    wt, pos, ptr = [], [], [0]
    for m in muts:
        g = list(fs.MUT.finditer(m))
        wt += [x.group(1) for x in g]; pos += [int(x.group(2)) for x in g]; ptr.append(len(pos))
    np.savez(f + ".tmp.npz", Z=Z[cap].astype(np.float32), y=y[cap], vf=vf, wt=np.array(wt, "U1"), pos=np.array(pos, np.int32), ptr=np.array(ptr, np.int64),
             sp=s28.spear(Z, y))
    os.replace(f + ".tmp.npz", f); del Z; gc.collect()
D = [np.load(os.path.join(WD, f"{i:03d}.npz")) for i in range(216)]
dmax = max(np.abs(D[i]["sp"] - SP[i]).max() for i in range(216)); print("max |Spearman rebuilt - original| over 216x95:", dmax); assert dmax < 1e-6
nr = np.array([len(d["y"]) for d in D]); off = np.r_[0, np.cumsum([d["ptr"][-1] for d in D])]
ptr = np.concatenate([[0]] + [d["ptr"][1:] + off[i] for i, d in enumerate(D)])
OUT = os.path.join(ROOT, "results", "compbio", "_cache"); os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "capped.npz"), Z=np.vstack([d["Z"] for d in D]), y=np.concatenate([d["y"] for d in D]),
                    vf=np.vstack([d["vf"] for d in D]).astype(np.float32), assay=np.repeat(np.arange(216), nr).astype(np.int16),
                    wt=np.concatenate([d["wt"] for d in D]), pos=np.concatenate([d["pos"] for d in D]), ptr=ptr, RHO=RHO, SP=SP, models=np.array(s28.MODELS))
dm = pd.read_csv(os.path.join(ROOT, "raw", "DMS_substitutions.csv")).set_index("DMS_id").loc[meta.DMS_id]
meta["target_seq"] = dm.target_seq.to_numpy()
meta[["DMS_id", "UniProt_ID", "cst", "taxon", "cst_i", "tax_i", "log10_neff_l", "log10_len", "seq_len", "fold", "target_seq"]].to_csv(os.path.join(OUT, "meta.csv"), index=False)
print("ALL DONE rows", nr.sum(), "bytes", os.path.getsize(os.path.join(OUT, "capped.npz")))

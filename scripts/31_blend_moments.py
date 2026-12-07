"""Reduce the 95-model score files to what the reference-protein theory needs (reads raw data only).
Per assay: C = corr of per-assay z-scores (95x95), b = corr(z, Blom-normal DMS) (95),
and a fixed random subsample (<=1500 variants) of z and DMS_score for Spearman checks.
Output: results/theory_blend/moments.npz . Resumable; per-assay cache in $BM_CACHE."""
import os, sys, time, zipfile
import numpy as np, pandas as pd
from statistics import NormalDist
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "raw", "zero_shot_substitutions_scores.zip")
CACHE = os.environ.get("BM_CACHE", os.path.join(os.path.expanduser("~"), "bm_cache"))
SP = pd.read_csv(os.path.join(ROOT, "results", "labelfree", "per_assay_model_spearman.csv"), index_col=0)
MODELS, IDS, NSUB = list(SP.columns), list(SP.index), 1500
_nd = NormalDist()

def one(i):
    f = os.path.join(CACHE, f"{i}.npz")
    if os.path.exists(f): return i
    d = pd.read_csv(zipfile.ZipFile(ZIP).open(IDS[i] + ".csv"), usecols=lambda c: c in set(MODELS) | {"DMS_score"})
    y = d.DMS_score.to_numpy(float); X = d[MODELS].to_numpy(float); del d
    n = len(y); assert not np.isnan(y).any() and not np.isnan(X).any()
    sd = X.std(0); assert (sd > 0).all(); X -= X.mean(0); X /= sd
    r = pd.Series(y).rank().to_numpy(); u, inv = np.unique((r - 0.375) / (n + 0.25), return_inverse=True)
    t = np.array([_nd.inv_cdf(p) for p in u])[inv]; t = (t - t.mean()) / t.std()
    C = X.T @ X / n; b = X.T @ t / n
    sub = np.sort(np.random.default_rng([7, i]).choice(n, min(n, NSUB), replace=False))
    np.savez(f + ".tmp.npz", C=C, b=b, Zs=X[sub].astype(np.float32), ys=y[sub], n=n); os.replace(f + ".tmp.npz", f)
    return i

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True); t0 = time.time(); budget = float(os.environ.get("BM_SECONDS", 1e9))
    todo = [i for i in range(len(IDS)) if not os.path.exists(os.path.join(CACHE, f"{i}.npz"))]
    with Pool(3, maxtasksperchild=4) as p:
        for k in range(0, len(todo), 6):
            if time.time() - t0 > budget: break
            p.map(one, todo[k:k + 6], chunksize=1)
    left = sum(not os.path.exists(os.path.join(CACHE, f"{i}.npz")) for i in range(len(IDS)))
    print(f"done {len(IDS) - left}/{len(IDS)} in {time.time() - t0:.0f}s")
    if left: sys.exit(0)
    Z = [np.load(os.path.join(CACHE, f"{i}.npz")) for i in range(len(IDS))]
    off = np.r_[0, np.cumsum([len(z["ys"]) for z in Z])]
    out = os.path.join(ROOT, "results", "theory_blend", "moments.npz")
    np.savez_compressed(out, ids=np.array(IDS), models=np.array(MODELS), C=np.stack([z["C"] for z in Z]).astype(np.float64),
                        b=np.stack([z["b"] for z in Z]), n=np.array([int(z["n"]) for z in Z]), off=off,
                        Zs=np.concatenate([z["Zs"] for z in Z]), ys=np.concatenate([z["ys"] for z in Z]))
    print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB")

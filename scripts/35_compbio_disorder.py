"""Comp-bio add-on, step 2: classify every residue of every target sequence from sequence alone.
metapredict (disorder score, predicted AlphaFold pLDDT) + Kyte-Doolittle hydrophobicity. No lab labels are read.
Usage: python 35_compbio_disorder.py <cache_dir with meta.csv, capped.npz> <out.npz>
Needs: numpy, pandas, torch, metapredict (3.1.x)."""
import sys
import numpy as np, pandas as pd
import metapredict as meta_p

CACHE, OUT = sys.argv[1], sys.argv[2]
KD = dict(zip("ARNDCQEGHILKMFPSTWYV", [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2]))
W = 19          # classic Kyte-Doolittle membrane window
FLOPPY = 0.5    # disorder threshold (fixed in PREREG.md)


def kd_window(s):
    h = np.array([KD.get(a, 0.0) for a in s]); half = W // 2
    c = np.r_[0.0, np.cumsum(h)]; lo = np.maximum(np.arange(len(h)) - half, 0); hi = np.minimum(np.arange(len(h)) + half + 1, len(h))
    return (c[hi] - c[lo]) / (hi - lo)


m = pd.read_csv(f"{CACHE}/meta.csv"); z = np.load(f"{CACHE}/capped.npz")
seqs = sorted(set(m.target_seq))
prof = {}
for k, s in enumerate(seqs):
    d = np.asarray(meta_p.predict_disorder(s), float); p = np.asarray(meta_p.predict_pLDDT(s), float)
    assert len(d) == len(s) == len(p)
    h = kd_window(s)
    tm = float(len(s) >= W and np.convolve([KD.get(a, 0.0) for a in s], np.ones(W) / W, "valid").max() > 1.6)
    prof[s] = (d, p, h, tm, float((d >= FLOPPY).mean()))
    if k % 40 == 0: print(f"{k}/{len(seqs)}", flush=True)

# per variant row
assay, ptr, pos, wt = z["assay"].astype(int), z["ptr"], z["pos"], z["wt"]
N = len(assay); BIO = np.zeros((N, 5), np.float32); ok = tot = 0
for a in range(len(m)):
    s = m.target_seq.iloc[a]; d, p, h, tm, frac = prof[s]
    rows = np.where(assay == a)[0]
    for r in rows:
        q = pos[ptr[r]:ptr[r + 1]] - 1
        inside = (q >= 0) & (q < len(s)); tot += len(q)
        ok += sum(s[i] == c for i, c, u in zip(np.clip(q, 0, len(s) - 1), wt[ptr[r]:ptr[r + 1]], inside) if u)
        q = np.clip(q, 0, len(s) - 1)
        BIO[r] = (d[q].mean(), p[q].mean(), frac, h[q].mean(), tm)
print(f"wild-type letter matches target sequence at {ok}/{tot} mutated positions = {ok / tot:.6f}")
np.savez_compressed(OUT, BIO=BIO, seqs=np.array(seqs, dtype=object),
                    disorder=np.concatenate([prof[s][0] for s in seqs]).astype(np.float32),
                    plddt=np.concatenate([prof[s][1] for s in seqs]).astype(np.float32),
                    lengths=np.array([len(s) for s in seqs]), version=meta_p.__version__)
floppy = BIO[:, 0] >= FLOPPY
per = pd.Series(floppy).groupby(assay).mean()
print("variant rows:", N, "| floppy-site rows:", int(floppy.sum()), f"({floppy.mean():.3f})")
print("assays with >=30% floppy rows:", int((per >= 0.3).sum()), "| with >=30 floppy and >=30 folded rows:",
      int(sum(((floppy[assay == a].sum() >= 30) and ((~floppy[assay == a]).sum() >= 30)) for a in range(len(m)))))
print("membrane-flag assays:", int(sum(prof[s][3] for s in m.target_seq)))

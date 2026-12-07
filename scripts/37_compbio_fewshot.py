"""Comp-bio add-on, step 4: pass the floppy/folded classification through the deliverable (few-label ridge stacker, B2).
Bars are in results/compbio/PREREG_ADDENDUM.md. Usage: python 37_compbio_fewshot.py <cache_dir> <profiles.npz> <outdir>
Needs: numpy, pandas, scipy. Imports the feature shuffle from 36_compbio_blend.py's definition (copied below)."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm

CACHE, PROF, OUT = sys.argv[1:4]
m = pd.read_csv(f"{CACHE}/meta.csv"); z = np.load(f"{CACHE}/capped.npz"); pr = np.load(PROF, allow_pickle=True)
Z = z["Z"].astype(float); y = z["y"]; vf = z["vf"]; assay = z["assay"].astype(int); ptr = z["ptr"]; pos = z["pos"]; BIO = pr["BIO"].astype(float)
NA = len(m); idx = [np.where(assay == a)[0] for a in range(NA)]; LAM = 100.0; R = 20; KS = [24, 48, 96]; B = 2000
KD = dict(zip("ARNDCQEGHILKMFPSTWYV", [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2]))
prots = np.array(sorted(m.UniProt_ID.unique())); rng = np.random.default_rng(0)
while True:
    perm = rng.permutation(len(prots))
    if not (perm == np.arange(len(prots))).any():
        break
lens = pr["lengths"]; seqs = list(pr["seqs"]); off = np.r_[0, np.cumsum(lens)]; sidx = {s: k for k, s in enumerate(seqs)}
first = m.drop_duplicates("UniProt_ID").set_index("UniProt_ID").target_seq
real = BIO[:, [0, 1, 3]]; fake = np.zeros_like(real)
for a in range(NA):
    donor = first[prots[perm[np.searchsorted(prots, m.UniProt_ID.iloc[a])]]]; k = sidx[donor]; Ld = len(donor); L = len(m.target_seq.iloc[a])
    d = pr["disorder"][off[k]:off[k + 1]]; p = pr["plddt"][off[k]:off[k + 1]]
    h = np.array([KD.get(c, 0.0) for c in donor]); cs = np.r_[0.0, np.cumsum(h)]
    lo = np.maximum(np.arange(Ld) - 9, 0); hi = np.minimum(np.arange(Ld) + 10, Ld); hw = (cs[hi] - cs[lo]) / (hi - lo)
    for r in idx[a]:
        q = pos[ptr[r]:ptr[r + 1]] - 1; q = np.clip((q / L * Ld).astype(int), 0, Ld - 1)
        fake[r] = (d[q].mean(), p[q].mean(), hw[q].mean())


def zs(X):
    sd = X.std(0); return (X - X.mean(0)) / np.where(sd > 1e-12, sd, 1.0) * (sd > 1e-12)


def spear(p, t):
    if np.ptp(p) == 0: return 0.0
    return float(np.corrcoef(rankdata(p), rankdata(t))[0, 1])


def fit(F, lab, t):
    Fc = F[lab] - F[lab].mean(0); tc = t - t.mean(); e, U = np.linalg.eigh(Fc @ Fc.T)
    return F @ (Fc.T @ (U @ ((U.T @ tc) / (e + LAM))))


fl = BIO[:, 0] >= 0.5; res = np.full((NA, len(KS), 3), np.nan); reg = np.full((NA, 2), np.nan)
for a in range(NA):
    i = idx[a]; n = len(i); Za = Z[i]; ya = y[i]
    X = [Za, np.column_stack([Za, zs(real[i])]), np.column_stack([Za, zs(fake[i])])]
    for ki, k in enumerate(KS):
        if n < 2 * k: continue
        acc = np.zeros(3); rg = []
        for r in range(R):
            lab = np.random.default_rng([37, a, k, r]).choice(n, k, replace=False); held = np.ones(n, bool); held[lab] = False
            t = norm.ppf((rankdata(ya[lab]) - 0.375) / (k + 0.25))
            for c in range(3):
                p = fit(X[c], lab, t); acc[c] += spear(p[held], ya[held])
                if c == 0 and k == 48:
                    f1 = held & ~fl[i]; f2 = held & fl[i]
                    if f1.sum() >= 30 and f2.sum() >= 30: rg.append((spear(p[f1], ya[f1]), spear(p[f2], ya[f2])))
        res[a, ki] = acc / R
        if rg: reg[a] = np.mean(rg, 0)
    if a % 50 == 0: print(a, flush=True)
up = m.UniProt_ID.to_numpy(); uu, inv = np.unique(up, return_inverse=True)
dr = np.random.default_rng(0).integers(0, len(uu), (B, len(uu))); cnt = np.zeros((B, len(uu))); np.add.at(cnt, (np.repeat(np.arange(B), len(uu)), dr.ravel()), 1); W = cnt[:, inv]
frac = np.array([fl[i].mean() for i in idx])
rows = []
for ki, k in enumerate(KS):
    have = ~np.isnan(res[:, ki, 0])
    for sname, s in [("all", have), ("floppy assays (>=30%)", have & (frac >= 0.3))]:
        for cname, c1, c0 in [("B2+BIO - B2", 1, 0), ("B2+BIO - B2+SHUF", 1, 2), ("B2+SHUF - B2", 2, 0)]:
            d = res[:, ki, c1] - res[:, ki, c0]; Ws = W[:, s]; ok = Ws.sum(1) > 0; bs = (Ws[ok] @ d[s]) / Ws[ok].sum(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(k=k, assays_set=sname, contrast=cname, assays=int(s.sum()), B2=res[s, ki, 0].mean(), mean_diff=d[s].mean(), lo=lo, hi=hi, wins=int((d[s] > 0).sum())))
con = pd.DataFrame(rows); con.to_csv(f"{OUT}/fewshot_contrasts.csv", index=False)
pd.DataFrame(dict(DMS_id=m.DMS_id, frac_floppy=frac, **{f"k{k}_{c}": res[:, ki, j] for ki, k in enumerate(KS) for j, c in enumerate(["B2", "BIO", "SHUF"])},
                  B2_k48_folded=reg[:, 0], B2_k48_floppy=reg[:, 1])).to_csv(f"{OUT}/fewshot_per_assay.csv", index=False)
print(con.round(4).to_string(index=False))
q = con[(con.k == 48) & (con.assays_set == "all")].set_index("contrast")
q1 = q.loc["B2+BIO - B2"]; q2 = q.loc["B2+BIO - B2+SHUF"]
print(f"Q1: {'PASS' if (q1.mean_diff >= 0.005 and q1.lo > 0) else 'FAIL'}   Q2: {'PASS' if q2.lo > 0 else 'FAIL'}")
h = ~np.isnan(reg[:, 0]); d = reg[h, 0] - reg[h, 1]; Ws = W[:, h]; ok = Ws.sum(1) > 0; bs = (Ws[ok] @ d) / Ws[ok].sum(1)
print(f"B2 k=48, same-assay: folded {reg[h, 0].mean():.4f}  floppy {reg[h, 1].mean():.4f}  drop {d.mean():.4f} [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]  assays {h.sum()}")

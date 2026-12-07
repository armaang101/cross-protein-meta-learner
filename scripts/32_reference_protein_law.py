"""Reference-protein law for the cross-protein blend: theory and every test of it.

Question: if the blend learns its weights from n other proteins, how does its accuracy
on new proteins grow with n, and can a pilot of 30 proteins forecast that?

Formula (pilot of m proteins, ridge penalty lam fixed):
    w_-u   = blend weights fitted without pilot protein u
    r_loo  = mean accuracy of w_-u on protein u's assays
    D      = mean of w_-u' C w_-u on those assays            (variance of the blended score)
    K      = (m-1) * sum_u (w_-u - mean)' Cbar (w_-u - mean) (jackknife wobble of the weights)
    r_hat(n) = r_loo * sqrt( D / (D - K * (1/(m-1) - 1/n)) )
i.e. r(n) = r_inf / sqrt(1 + kappa/n).

Needs  results/theory_blend/moments.npz          (made by scripts/31_blend_moments.py)
       results/crossprot_v3/study_folds.csv
Run    python scripts/32_reference_protein_law.py [project_dir] [out_dir]
Needs numpy and pandas; matplotlib only for the figure.

Code written with AI assistance (Claude); declare this in the AI-use note.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "theory_blend" / "rerun"
OUT.mkdir(parents=True, exist_ok=True)
LAMS = [0.01, 0.03, 0.1, 0.3, 1.0]

# ---------------------------------------------------------------- data
Q = np.load(ROOT / "results" / "theory_blend" / "moments.npz")
ids, models = Q["ids"].astype(str), Q["models"].astype(str)
C, b, off, Zs, ys = Q["C"], Q["b"], Q["off"], Q["Zs"], Q["ys"]
M = C.shape[1]
I = np.eye(M)
meta = pd.read_csv(ROOT / "results" / "crossprot_v3" / "study_folds.csv").set_index("DMS_id").loc[ids]
UNI = meta.UniProt_ID.to_numpy().astype(str)      # one unit = one protein
GROUP = meta.group.to_numpy().astype(str)         # one unit = one lab-study group


def avg_rank(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


YR = []
for i in range(len(ids)):
    r = avg_rank(ys[off[i]:off[i + 1]])
    r -= r.mean()
    YR.append(r / np.linalg.norm(r))


def spear(i, w):
    """Spearman of blend w on assay i (fixed subsample of at most 1500 variants)."""
    r = avg_rank(Zs[off[i]:off[i + 1]] @ w.astype(np.float32))
    r -= r.mean()
    return float(r @ YR[i] / np.linalg.norm(r))


def rN(w, idx):
    """Correlation of blend w with normal-scored measurements, one value per assay in idx."""
    den = np.einsum("k,ikl,l->i", w, C[idx], w, optimize=True)
    return b[idx] @ w / np.sqrt(den)


class Units:
    """Reference units (proteins or study groups). weight='unit' gives each unit one vote."""

    def __init__(self, labels, weight="assay", drop=()):
        self.names = [u for u in np.unique(labels) if u not in drop]
        self.A = {u: np.where(labels == u)[0] for u in self.names}
        f = {u: (1.0 / len(self.A[u]) if weight == "unit" else 1.0) for u in self.names}
        self.G = {u: C[self.A[u]].sum(0) * f[u] for u in self.names}
        self.H = {u: b[self.A[u]].sum(0) * f[u] for u in self.names}
        self.N = {u: len(self.A[u]) * f[u] for u in self.names}
        self.weight = weight

    def solve(self, S, lam):
        g = sum(self.G[u] for u in S)
        h = sum(self.H[u] for u in S)
        n = sum(self.N[u] for u in S)
        return np.linalg.solve(g / n + lam * I, h / n)

    def average(self, per_unit):
        if self.weight == "unit":
            return float(np.mean([v.mean() for v in per_unit]))
        return float(np.concatenate(per_unit).mean())

    def pilot(self, P, lam, with_spearman=False):
        g = sum(self.G[u] for u in P)
        h = sum(self.H[u] for u in P)
        tot = sum(self.N[u] for u in P)
        W = np.stack([np.linalg.solve((g - self.G[u]) / (tot - self.N[u]) + lam * I,
                                      (h - self.H[u]) / (tot - self.N[u])) for u in P])
        acc, den, sp = [], [], []
        for k, u in enumerate(P):
            j = self.A[u]
            de = np.einsum("k,ikl,l->i", W[k], C[j], W[k], optimize=True)
            acc.append(b[j] @ W[k] / np.sqrt(de))
            den.append(de)
            if with_spearman:
                sp += [spear(i, W[k]) for i in j]
        d = W - W.mean(0)
        if self.weight == "unit":
            Cbar = np.mean([C[self.A[u]].mean(0) for u in P], axis=0)
        else:
            Cbar = C[np.concatenate([self.A[u] for u in P])].mean(0)
        return dict(m=len(P), r=self.average(acc), D=self.average(den),
                    K=float((len(P) - 1) * np.sum((d @ Cbar) * d)),
                    S=float(np.mean(sp)) if with_spearman else np.nan)


def rhat(st, n):
    gap = st["D"] - st["K"] * (1 / (st["m"] - 1) - 1 / n)
    return st["r"] * np.sqrt(st["D"] / max(gap, 0.2 * st["D"]))   # floor was never hit


def curve_fit_gain(U, P, lam, rng, n0=30, n1=90):
    """Baseline: fit r = a - c/k to the pilot's own small learning curve."""
    ks = np.array([8, 12, 16, 20, 24])
    vals = []
    for k in ks:
        v = []
        for _ in range(20):
            q = rng.permutation(len(P))
            tr = [P[i] for i in q[:k]]
            te = np.concatenate([U.A[P[i]] for i in q[k:]])
            v.append(rN(U.solve(tr, lam), te).mean())
        vals.append(np.mean(v))
    X = np.column_stack([np.ones(len(ks)), -1 / ks])
    _, c = np.linalg.lstsq(X, np.array(vals), rcond=None)[0]
    return c * (1 / n0 - 1 / n1)


def random_splits(U, units, lam, ntest, grid, seed=1, R=200, m=30,
                  with_spearman=False, with_curve=False):
    """Each repeat: random test units; the rest is the reference pool; pilot = first m of pool."""
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(R):
        q = rng.permutation(len(units))
        test = [units[i] for i in q[:ntest]]
        pool = [units[i] for i in q[ntest:]]
        P = pool[:m]
        te = np.concatenate([U.A[u] for u in test])
        st = U.pilot(P, lam, with_spearman)
        cf = curve_fit_gain(U, P, lam, np.random.default_rng([seed, rep])) if with_curve else np.nan
        for n in grid:
            w = U.solve(pool[:n], lam)
            row = dict(rep=rep, n=n, lam=lam, pred=rhat(st, n),
                       act=U.average([rN(w, U.A[u]) for u in test]), cf=cf)
            if with_spearman:
                row["actS"] = float(np.mean([spear(i, w) for i in te]))
                row["predS"] = rhat(st, n) + st["S"] - st["r"]
            for name, col in (("VenusREM", None), ("plain", None)):
                v = np.full(M, 1.0 / M) if name == "plain" else (models == "VenusREM").astype(float)
                row[name] = U.average([rN(v, U.A[u]) for u in test])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- protein split (as pre-registered)
P_ = Units(UNI)
perm = np.random.default_rng(2026).permutation(len(P_.names))
LOCK = {P_.names[i] for i in perm[:62]}
DEV = [u for u in P_.names if u not in LOCK]
LOCK_idx = np.concatenate([P_.A[u] for u in P_.names if u in LOCK])


def lockbox(lam, grid=(10, 20, 30, 60, 124), seed=11, R=200, m=30):
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(R):
        q = rng.permutation(len(DEV))
        pool = [DEV[i] for i in q]
        st = P_.pilot(pool[:m], lam)
        for n in grid:
            w = P_.solve(pool[:n], lam)
            rows.append(dict(rep=rep, n=n, lam=lam, pred=rhat(st, n), act=rN(w, LOCK_idx).mean(),
                             actS=np.mean([spear(i, w) for i in LOCK_idx]) if lam == 0.1 else np.nan,
                             VenusREM=rN((models == "VenusREM").astype(float), LOCK_idx).mean(),
                             plain=rN(np.full(M, 1.0 / M), LOCK_idx).mean()))
    return pd.DataFrame(rows)


score = []


def judge(d, label, status, a, z):
    t = d.groupby("n")[["pred", "act"]].mean()
    level = float((t.pred - t.act).abs().max())
    gp, ga = t.pred[z] - t.pred[a], t.act[z] - t.act[a]
    shift = float(((t.pred - t.pred[a]) - (t.act - t.act[a])).abs().max())
    score.append(dict(test=label, status=status, level_max_error=level, change_max_error=shift,
                      gain_from=a, gain_to=z, gain_predicted=gp, gain_actual=ga, gain_ratio=gp / ga))
    print(f"\n== {label}  [{status}]")
    print(t.round(4).to_string())
    print(f"level max error {level:.4f} | gain {a}->{z}: predicted {gp:.4f}, actual {ga:.4f}, ratio {gp / ga:.2f}")
    return t


def penalty_regret(d):
    d = d.reset_index(drop=True)
    actual = d.groupby(["n", "lam"]).act.mean().unstack()
    picked = d.loc[d.groupby(["rep", "n"]).pred.idxmax().to_numpy()]
    reg = actual.max(axis=1) - picked.groupby("n").act.mean()
    print("penalty chosen by theory, loss against best fixed penalty:", reg.round(4).to_dict())
    print("loss of a fixed 0.1 / 0.3:",
          (actual.max(axis=1) - actual[0.1]).round(4).to_dict(), "/",
          (actual.max(axis=1) - actual[0.3]).round(4).to_dict())


# 1. development proteins, pre-set bars G1-G4
dev = random_splits(P_, DEV, 0.1, 34, (10, 20, 30, 50, 90), with_spearman=True, with_curve=True)
dev.to_csv(OUT / "dev.csv", index=False)
t = judge(dev, "Development proteins", "pre-set bars", 30, 90)
wide = {c: dev.pivot(index="rep", columns="n", values=c) for c in ("pred", "act")}
gain_hat, gain = wide["pred"][90] - wide["pred"][30], wide["act"][90] - wide["act"][30]
cf = dev[dev.n == 30].set_index("rep").cf
print(f"G1 level {(t.pred - t.act).abs().max():.4f} <= .010")
print(f"G2 gain off by {abs(gain_hat.mean() / gain.mean() - 1):.0%} (<= 25%); per-repeat error theory "
      f"{(gain_hat - gain).abs().mean():.4f}, no-change {gain.abs().mean():.4f}, curve fit {(cf - gain).abs().mean():.4f}")
s = dev.groupby("n")[["predS", "actS"]].mean()
print(f"G3 Spearman max error {(s.predS - s.actS).abs().max():.4f} <= .012")
dev_lam = pd.concat([random_splits(P_, DEV, lam, 34, (10, 20, 30, 50, 90)) for lam in LAMS])
dev_lam.to_csv(OUT / "dev_penalty.csv", index=False)
print("G4:")
penalty_regret(dev_lam)

# 2. locked-away proteins, scored once with the formula frozen (bars L1, L2)
lk = lockbox(0.1)
lk.to_csv(OUT / "lockbox.csv", index=False)
t = judge(lk, "Locked-away proteins", "pre-set bars, run once", 30, 124)
print(f"L1 change-from-30 max error {((t.pred - t.pred[30]) - (t.act - t.act[30])).abs().max():.4f} <= .010")
print(f"L2 gain ratio {(t.pred[124] - t.pred[30]) / (t.act[124] - t.act[30]):.3f}; bar 0.75-1.25")
print("Spearman:", lk.groupby("n").actS.mean().round(4).to_dict())
print("share of reference draws with 10 proteins that beat VenusREM:",
      float((lk[lk.n == 10].act > lk[lk.n == 10].VenusREM).mean()))
lk_lam = pd.concat([lockbox(lam) for lam in LAMS])
lk_lam.to_csv(OUT / "lockbox_penalty.csv", index=False)
print("penalty choice on locked-away proteins (added after the lockbox was opened):")
penalty_regret(lk_lam)

# 3. added later: whole lab-study groups as units
G_ = Units(GROUP)
sizes = pd.Series(GROUP).value_counts()
GIANT = sizes.index[0]
print(f"\nlargest study group holds {sizes.iloc[0]} of {len(ids)} assays")
sg = random_splits(G_, G_.names, 0.1, 30, (10, 20, 30, 50, 77))
sg.to_csv(OUT / "study_groups.csv", index=False)
judge(sg, "Study groups", "added later, formula unchanged", 30, 77)
nog = Units(GROUP, drop=(GIANT,))
ng = random_splits(nog, nog.names, 0.1, 30, (10, 20, 30, 50, 76))
ng.to_csv(OUT / "study_groups_without_largest.csv", index=False)
judge(ng, "Study groups, largest removed", "diagnostic after failure", 30, 76)
ov = Units(GROUP, weight="unit")
o = random_splits(ov, ov.names, 0.1, 30, (10, 20, 30, 50, 77))
o.to_csv(OUT / "study_groups_one_vote.csv", index=False)
judge(o, "Study groups, one vote each", "fix chosen after failure (post hoc)", 30, 77)


# 4. post hoc: bias-corrected jackknife (second-order, Efron-Stein)
def corrected_K(U, P, lam, st):
    m = len(P)
    G = np.stack([U.G[u] for u in P])
    H = np.stack([U.H[u] for u in P])
    N = np.array([U.N[u] for u in P])
    g, h, n = G.sum(0), H.sum(0), N.sum()
    W = np.stack([np.linalg.solve((g - G[k]) / (n - N[k]) + lam * I, (h - H[k]) / (n - N[k])) for k in range(m)])
    wf = np.linalg.solve(g / n + lam * I, h / n)
    Qs = []
    for i, j in itertools.combinations(range(m), 2):
        w2 = np.linalg.solve((g - G[i] - G[j]) / (n - N[i] - N[j]) + lam * I,
                             (h - H[i] - H[j]) / (n - N[i] - N[j]))
        Qs.append(m * wf - (m - 1) * (W[i] + W[j]) + (m - 2) * w2)
    Qs = np.array(Qs)
    Qs -= Qs.mean(0)
    Cbar = C[np.concatenate([U.A[u] for u in P])].mean(0)
    return st["K"] - m * np.sum((Qs @ Cbar) * Qs) / (m * (m - 1))


rng = np.random.default_rng(1)
rows = []
for rep in range(200):
    q = rng.permutation(len(DEV))
    te = np.concatenate([P_.A[DEV[i]] for i in q[:34]])
    pool = [DEV[i] for i in q[34:]]
    st = P_.pilot(pool[:30], 0.1)
    st2 = dict(st, K=corrected_K(P_, pool[:30], 0.1, st))
    for n in (10, 20, 30, 50, 90):
        rows.append(dict(rep=rep, n=n, pred=rhat(st2, n), act=rN(P_.solve(pool[:n], 0.1), te).mean(),
                         Kratio=st2["K"] / st["K"]))
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "dev_corrected_jackknife.csv", index=False)
judge(t2, "Development proteins, corrected jackknife", "post hoc", 30, 90)

# 5. simulation where the truth is known and the assumptions hold
dev_assays = np.concatenate([P_.A[u] for u in DEV])
Cpop = C[dev_assays].mean(0)
Bu = np.stack([P_.H[u] / P_.N[u] for u in DEV])
mu = Bu.mean(0)
X = (Bu - mu) / np.sqrt(len(DEV) - 1)
rows = []
for lam in (0.1, 0.01):
    rng = np.random.default_rng(5)
    for rep in range(150):
        draw = mu + rng.standard_normal((124, X.shape[0])) @ X
        h = draw[:30].sum(0)
        W = np.stack([np.linalg.solve(Cpop + lam * I, (h - draw[k]) / 29) for k in range(30)])
        den = np.array([w @ Cpop @ w for w in W])
        acc = np.array([W[k] @ draw[k] for k in range(30)]) / np.sqrt(den)
        d = W - W.mean(0)
        st = dict(m=30, r=acc.mean(), D=den.mean(), K=29 * np.sum((d @ Cpop) * d))
        for n in (10, 30, 124):
            w = np.linalg.solve(Cpop + lam * I, draw[:n].mean(0))
            rows.append(dict(rep=rep, n=n, lam=lam, pred=rhat(st, n), act=w @ mu / np.sqrt(w @ Cpop @ w)))
sim = pd.DataFrame(rows)
sim.to_csv(OUT / "simulation.csv", index=False)
judge(sim[sim.lam == 0.1], "Simulation (assumptions true)", "check of the maths", 30, 124)

S = pd.DataFrame(score)
S.to_csv(OUT / "scorecard.csv", index=False)
print("\n" + S.round(4).to_string(index=False))

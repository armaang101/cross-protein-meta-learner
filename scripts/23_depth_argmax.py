"""Depth-argmax analysis (IMLO_DEPTH_ARGMAX_BRIEF). Choices are frozen at the top of DEPTH_REPORT.md.
Usage: py -3.13 -I 23_depth_argmax.py <proteingym_dir>
Reads results/crossfam/param_counts.csv (read only), writes results/crossfam_depth/ and plots/crossfam_depth/.
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "2"  # at most 2 cores
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]
OUT = os.path.join(root, "results", "crossfam_depth"); PL = os.path.join(root, "plots", "crossfam_depth")
os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
B = NPERM = 10_000
SS = np.random.SeedSequence(0).spawn(10)
FAMS = ["ESM-2", "ProGen2", "ProGen3", "RITA", "CARP", "Tranception-noR"]
REP = FAMS[1:]  # replication families; ESM-2 = discovery
GROUP = {f: ("discovery" if f == "ESM-2" else "replication") for f in FAMS}

# ---------------------------------------------------------------- data
mp = pd.read_csv(os.path.join(root, "results", "crossfam", "param_counts.csv"))
mp.to_csv(os.path.join(OUT, "map_used.csv"), index=False)
meta = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv"))
sc = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv"))
df = meta.merge(sc, left_on="DMS_id", right_on="DMS ID", how="inner", validate="one_to_one", suffixes=("", "_scorefile"))
assert len(df) == 217
ratio = df.MSA_N_eff / df.MSA_len / df.MSA_Neff_L
norm_check = dict(median=float(ratio[df.MSA_Neff_L > 0].median()),
                  share_within_1pct=float((abs(ratio[df.MSA_Neff_L > 0] - 1) < 0.01).mean()),
                  min=float(ratio[df.MSA_Neff_L > 0].min()), max=float(ratio[df.MSA_Neff_L > 0].max()))
excluded = df.loc[df.MSA_Neff_L <= 0, "DMS_id"].tolist()
df = df[df.MSA_Neff_L > 0].reset_index(drop=True); N = len(df)
d = np.log10(df.MSA_Neff_L.to_numpy()); z = (d - d.mean()) / d.std(ddof=1)
prot = pd.factorize(df.UniProt_ID)[0]; P = prot.max() + 1
taxon = df.taxon.to_numpy(); cat = df.MSA_Neff_L_category.map({"Low": 0, "Medium": 1, "High": 2}).to_numpy(float)
assert not np.isnan(cat).any()

CK = {f: mp[mp.family == f].sort_values(["used_c", "checkpoint"]).reset_index(drop=True) for f in FAMS}
Y = {f: df[CK[f].score_column].to_numpy(float) for f in FAMS}  # N x n_ckpt
X = {f: np.log10(CK[f].used_c.to_numpy(float)) for f in FAMS}
for f in FAMS: assert not np.isnan(Y[f]).any()


def slopes(yf, xf):
    xc = xf - xf.mean(); return (yf - yf.mean(1, keepdims=True)) @ xc / (xc @ xc)
BETA = {f: slopes(Y[f], X[f]) for f in FAMS}
MEAN = {f: Y[f].mean(1) for f in FAMS}


def boot_weights(idx_assays, ss, nb=B):
    """UniProt-clustered bootstrap: nb x len(idx) assay weights (counts)."""
    pr = prot[idx_assays]; up, inv = np.unique(pr, return_inverse=True)
    draws = np.random.default_rng(ss).integers(0, len(up), (nb, len(up)))
    cnt = np.zeros((nb, len(up)))
    np.add.at(cnt, (np.repeat(np.arange(nb), len(up)), draws.ravel()), 1)
    return cnt[:, inv]


def ci(a): return np.percentile(a, [2.5, 97.5])
def fmt(e, lo, hi, nd=4): return f"{e:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ---------------------------------------------------------------- Task 1: argmax table
edges = np.quantile(d, [.25, .5, .75]); Q = np.searchsorted(edges, d, side="left")  # Q1: d <= q25
qlab = ["Q1 (shallowest)", "Q2", "Q3", "Q4 (deepest)"]
rows, longrows = [], []
for qi in range(4):
    ia = np.where(Q == qi)[0]; W = boot_weights(ia, SS[0].spawn(4)[qi])
    for f in FAMS:
        yq = Y[f][ia]; m = yq.mean(0); ib = int(np.argmax(m)); il = len(m) - 1  # argmax: first = smaller on ties
        diff = yq[:, il] - yq[:, ib]; db = W @ diff / W.sum(1); lo, hi = ci(db)
        sig = bool(ib != il and (hi < 0 or lo > 0))
        for j, c in CK[f].iterrows():
            longrows.append(dict(family=f, group=GROUP[f], quartile=qlab[qi], checkpoint=c.checkpoint,
                                 params=c.used_c, mean_spearman=m[j], is_best=j == ib, is_largest=j == il))
        rows.append(dict(family=f, group=GROUP[f], quartile=qlab[qi],
                         log10_neffL_range=f"{d[ia].min():.2f} to {d[ia].max():.2f}", n_assays=len(ia),
                         n_proteins=len(np.unique(prot[ia])),
                         means=";".join(f"{c}={v:.4f}" for c, v in zip(CK[f].checkpoint, m)),
                         best=CK[f].checkpoint[ib], best_params=CK[f].used_c[ib], best_mean=m[ib],
                         largest=CK[f].checkpoint[il], largest_mean=m[il],
                         largest_minus_best=diff.mean(), ci_lo=lo, ci_hi=hi,
                         largest_minus_best_ci=fmt(diff.mean(), lo, hi), ci_excludes_zero=sig))
t1 = pd.DataFrame(rows); t1.to_csv(os.path.join(OUT, "argmax_table.csv"), index=False)
pd.DataFrame(longrows).to_csv(os.path.join(OUT, "argmax_means_long.csv"), index=False)
pd.DataFrame(dict(DMS_id=df.DMS_id, UniProt_ID=df.UniProt_ID, taxon=taxon, log10_neffL=d, z=z, quartile=Q + 1,
                  category=df.MSA_Neff_L_category, **{f"beta_{f}": BETA[f] for f in FAMS},
                  **{f"mean_{f}": MEAN[f] for f in FAMS})).to_csv(os.path.join(OUT, "slopes_per_assay.csv"), index=False)


# ---------------------------------------------------------------- regression machinery
def design(kind, f, idx):
    """Returns design matrix (len(idx) x p); column 1 is the depth regressor."""
    one = np.ones(len(idx))
    if kind in ("primary", "drop_viral"): return np.c_[one, z[idx]]
    if kind == "category": return np.c_[one, cat[idx]]
    if kind == "taxon_fe":
        dm = [(taxon[idx] == t).astype(float) for t in ["Prokaryote", "Eukaryote", "Virus"]]
        return np.c_[one, z[idx], np.array(dm).T]
    if kind == "mean_control":
        m = MEAN[f]; m = (m - m.mean()) / m.std(ddof=1); return np.c_[one, z[idx], m[idx]]
    raise ValueError(kind)


def wls_gamma(Xd, y, W):
    """Coefficient 1 of weighted LS for each row of weights W (nb x n)."""
    XtWX = np.einsum("bi,ij,ik->bjk", W, Xd, Xd); XtWy = W @ (Xd * y[:, None])
    return np.einsum("bjk,bk->bj", np.linalg.pinv(XtWX), XtWy)[:, 1]


def ols_gamma(Xd, y): return np.linalg.lstsq(Xd, y, rcond=None)[0][1]


def dl(g, v):
    g, v = np.asarray(g), np.asarray(v); w = 1 / v; fe = (w * g).sum() / w.sum()
    Qs = (w * (g - fe) ** 2).sum(); k = len(g); C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Qs - (k - 1)) / C); ws = 1 / (v + tau2); est = (ws * g).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum()); I2 = max(0.0, (Qs - (k - 1)) / Qs) if Qs > 0 else 0.0
    return dict(est=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se, tau2=tau2, I2=I2, ws=ws)


def run_check(kind, idx, ss):
    W = boot_weights(idx, ss)
    out = {}
    for f in FAMS:
        Xd = design(kind, f, idx); y = BETA[f][idx]
        g = ols_gamma(Xd, y); gb = wls_gamma(Xd, y, W)
        out[f] = dict(gamma=g, boot=gb, se=gb.std(ddof=1), lo=ci(gb)[0], hi=ci(gb)[1])
    pool = dl([out[f]["gamma"] for f in REP], [out[f]["se"] ** 2 for f in REP])
    jb = sum(pool["ws"][i] * out[f]["boot"] for i, f in enumerate(REP)) / pool["ws"].sum()
    pool["joint_lo"], pool["joint_hi"] = ci(jb)
    nneg = sum(out[f]["gamma"] < 0 for f in REP)
    pool["n_neg"] = int(nneg); pool["G4_a"] = bool(pool["hi"] < 0); pool["G4_b"] = bool(nneg >= 4)
    pool["G4"] = pool["G4_a"] and pool["G4_b"]
    return out, pool


ALL = np.arange(N)
prim, ppool = run_check("primary", ALL, SS[1])

# permutation within taxon (one permutation per iteration, shared across families)
rng = np.random.default_rng(SS[2]); zc_obs = {f: prim[f]["gamma"] for f in FAMS}
perm_le = {f: 0 for f in FAMS}; perm_ge = {f: 0 for f in FAMS}; perm_pool_le = 0; perm_vals = {f: [] for f in FAMS}
groups = [np.where(taxon == t)[0] for t in np.unique(taxon)]
bc = {f: BETA[f] - BETA[f].mean() for f in FAMS}
for it in range(NPERM):
    zp = z.copy()
    for gi in groups: zp[gi] = z[rng.permutation(gi)]
    zpc = zp - zp.mean(); den = zpc @ zpc
    gp = {f: (zpc @ bc[f]) / den for f in FAMS}
    for f in FAMS:
        perm_le[f] += gp[f] <= zc_obs[f]; perm_ge[f] += gp[f] >= zc_obs[f]; perm_vals[f].append(gp[f])
    perm_pool_le += sum(ppool["ws"][i] * gp[f] for i, f in enumerate(REP)) / ppool["ws"].sum() <= ppool["est"]
srows = []
for f in FAMS:
    r = prim[f]
    srows.append(dict(row=f, group=GROUP[f], n_checkpoints=len(CK[f]), n_assays=N, n_proteins=P,
                      mean_slope_a=BETA[f].mean(), gamma=r["gamma"], ci_lo=r["lo"], ci_hi=r["hi"],
                      gamma_ci=fmt(r["gamma"], r["lo"], r["hi"]), boot_se=r["se"],
                      p_perm_one_sided=(1 + perm_le[f]) / (1 + NPERM), p_perm_two_sided=min(1.0, 2 * min(1 + perm_le[f], 1 + perm_ge[f]) / (1 + NPERM)),  # 2 x smaller tail (null not centred on 0)
                      perm_null_median=float(np.median(perm_vals[f])),
                      share_boot_negative=float((r["boot"] < 0).mean())))
srows.append(dict(row="Pooled replication (DL random effects, 5 families)", group="replication", n_assays=N, n_proteins=P,
                  gamma=ppool["est"], ci_lo=ppool["lo"], ci_hi=ppool["hi"], gamma_ci=fmt(ppool["est"], ppool["lo"], ppool["hi"]),
                  boot_se=ppool["se"], tau2=ppool["tau2"], I2=ppool["I2"],
                  joint_boot_ci=f"[{ppool['joint_lo']:.4f}, {ppool['joint_hi']:.4f}]",
                  p_perm_one_sided=(1 + perm_pool_le) / (1 + NPERM),
                  n_rep_negative=ppool["n_neg"], G4_a=ppool["G4_a"], G4_b=ppool["G4_b"], G4=ppool["G4"]))
t2 = pd.DataFrame(srows); t2.to_csv(os.path.join(OUT, "slopes.csv"), index=False)

# ---------------------------------------------------------------- Task 3: confounds
crow = []
def add_rows(name, idx, res, pool):
    for f in FAMS:
        r = res[f]; crow.append(dict(check=name, row=f, group=GROUP[f], n_assays=len(idx), n_proteins=len(np.unique(prot[idx])),
                                     gamma=r["gamma"], ci_lo=r["lo"], ci_hi=r["hi"], gamma_ci=fmt(r["gamma"], r["lo"], r["hi"])))
    crow.append(dict(check=name, row="Pooled replication (DL)", group="replication", n_assays=len(idx),
                     n_proteins=len(np.unique(prot[idx])), gamma=pool["est"], ci_lo=pool["lo"], ci_hi=pool["hi"],
                     gamma_ci=fmt(pool["est"], pool["lo"], pool["hi"]), tau2=pool["tau2"],
                     joint_boot_ci=f"[{pool['joint_lo']:.4f}, {pool['joint_hi']:.4f}]",
                     n_rep_negative=pool["n_neg"], G4_a=pool["G4_a"], G4_b=pool["G4_b"], G4=pool["G4"]))
add_rows("0 primary (z)", ALL, prim, ppool)
for k, (name, kind, idx) in enumerate([("1 taxon fixed effects", "taxon_fe", ALL),
                                       ("2 drop viral assays", "drop_viral", np.where(taxon != "Virus")[0]),
                                       ("3 category Low/Med/High (0/1/2) instead of z", "category", ALL),
                                       ("4 control for assay mean score", "mean_control", ALL)]):
    res, pool = run_check(kind, idx, SS[3 + k]); add_rows(name, idx, res, pool)
# 5: leave one protein out (variances fixed at full-data bootstrap SE)
vrep = [prim[f]["se"] ** 2 for f in REP]; lp, le = [], []
uprot = df.UniProt_ID.unique()
for u in uprot:
    idx = np.where(df.UniProt_ID.to_numpy() != u)[0]
    g = [ols_gamma(design("primary", f, idx), BETA[f][idx]) for f in FAMS]
    lp.append(dl(g[1:], vrep)["est"]); le.append(g[0])
lp, le = np.array(lp), np.array(le)
for nm, arr in [("Pooled replication (DL)", lp), ("ESM-2", le)]:
    crow.append(dict(check=f"5 leave-one-protein-out ({len(uprot)} drops)", row=nm, group=("discovery" if nm == "ESM-2" else "replication"),
                     n_assays=N, n_proteins=P, gamma_min=arr.min(), protein_at_min=uprot[arr.argmin()],
                     gamma_max=arr.max(), protein_at_max=uprot[arr.argmax()], n_drops_gamma_ge_0=int((arr >= 0).sum())))
t3 = pd.DataFrame(crow); t3.to_csv(os.path.join(OUT, "confounds.csv"), index=False)
pd.DataFrame([dict(n_assays=N, excluded=";".join(excluded), q25=edges[0], q50=edges[1], q75=edges[2],
                   neffL_over_Neff_div_MSAlen_median=norm_check["median"], share_within_1pct=norm_check["share_within_1pct"],
                   ratio_min=norm_check["min"], ratio_max=norm_check["max"], n_proteins=P)]).to_csv(
    os.path.join(OUT, "setup.csv"), index=False)

# ---------------------------------------------------------------- figures
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
# heatmap
M = np.array([[np.log10(t1[(t1.family == f) & (t1.quartile == q)].best_params.iloc[0]) for q in qlab] for f in FAMS])
fig, ax = plt.subplots(figsize=(8.6, 4.6))
im = ax.imshow(M, cmap="Blues", vmin=5.5, vmax=10.5, aspect="auto")
for i, f in enumerate(FAMS):
    for j, q in enumerate(qlab):
        r = t1[(t1.family == f) & (t1.quartile == q)].iloc[0]
        txt = r.best.split("_", 1)[1] + (" *" if r.ci_excludes_zero else "")
        col = "#fcfcfb" if M[i, j] > 8.6 else INK
        ax.text(j, i - 0.12, txt, ha="center", va="center", color=col, fontsize=9.5, fontweight="bold" if r.ci_excludes_zero else None)
        ax.text(j, i + 0.22, f"L-B {r.largest_minus_best:+.3f}", ha="center", va="center", color=col, fontsize=7.5)
        if r.ci_excludes_zero:
            ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, fill=False, ec=INK, lw=2))
nq = t1[t1.family == FAMS[0]]
ax.set_xticks(range(4), [f"{q}\nlog10 NeffL {r}\nn={n}, prot={p}" for q, r, n, p in
                         zip(qlab, nq.log10_neffL_range, nq.n_assays, nq.n_proteins)], fontsize=8)
ax.set_yticks(range(6), [f"{f} ({GROUP[f][:4]}.)" for f in FAMS])
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("log10 params of best checkpoint")
ax.set_title("Best checkpoint by MSA-depth quartile (216 assays). Box/* = largest-minus-best CI excludes 0",
             loc="left", fontsize=9.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(PL, "argmax_heatmap.png"), dpi=160); plt.close(fig)
# forest
fr = t2.copy(); fig, ax = plt.subplots(figsize=(7.4, 4.2)); ys = np.arange(len(fr))[::-1]
for y, r in zip(ys, fr.itertuples()):
    pooled = r.row.startswith("Pooled"); colr = "#2a78d6" if r.group == "discovery" else "#eb6834"
    ax.plot([r.ci_lo, r.ci_hi], [y, y], color=colr, lw=2)
    ax.plot(r.gamma, y, marker="D" if pooled else "o", ms=10 if pooled else 7, color=colr, mec=BG, mew=1)
    ax.text(1.02, y, r.gamma_ci, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
ax.axvline(0, color=INK2, lw=1, ls="--")
ax.set_yticks(ys, [("Pooled replication (DL)" if r.startswith("Pooled") else r) for r in fr.row])
ax.plot([], [], "o", color="#2a78d6", label="discovery (ESM-2)"); ax.plot([], [], "o", color="#eb6834", label="replication")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_xlabel("gamma: change in per-assay scaling slope per 1 SD of log10 NeffL (95% clustered CI)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Depth dependence of scaling slope (216 assays, 186 proteins)", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(PL, "slopes_forest.png"), dpi=160); plt.close(fig)
print("done")

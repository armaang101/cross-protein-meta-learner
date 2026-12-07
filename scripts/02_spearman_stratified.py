"""Task 3: per-assay Spearman for ESM-2 (and ProGen2) sizes, aggregate inverted-U with
bootstrap CIs over assays, and stratification by MSA depth quartile and taxon.

Usage: python -I 02_spearman_stratified.py <proteingym_dir>
"""
import sys, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1]
R = os.path.join(root, "results"); P = os.path.join(root, "plots")
os.makedirs(R, exist_ok=True); os.makedirs(P, exist_ok=True)
rng = np.random.default_rng(20261125)
B = 5000

FAM = {
    "ESM2": (["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"],
             ["8M", "35M", "150M", "650M", "3B", "15B"]),
    "ProGen2": (["Progen2_small", "Progen2_medium", "Progen2_base", "Progen2_large", "Progen2_xlarge"],
                ["small\n151M", "medium\n764M", "base\n764M", "large\n2.7B", "xlarge\n6.4B"]),
}
ALL = FAM["ESM2"][0] + FAM["ProGen2"][0]

ref = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv"))
scores = pd.read_csv(os.path.join(root, "data", "esm2_progen2_scores_subset.csv.gz"))

# ---- 1. per-assay Spearman (tidy)
rows = []
for dms_id, g in scores.groupby("DMS_id", sort=True):
    for m in ALL:
        ok = g["DMS_score"].notna() & g[m].notna()
        rho = spearmanr(g.loc[ok, "DMS_score"], g.loc[ok, m]).statistic
        rows.append({"DMS_id": dms_id, "model": m, "family": "ESM2" if m.startswith("ESM2") else "ProGen2",
                     "n_variants": int(ok.sum()), "spearman": rho})
tidy = pd.DataFrame(rows)
meta = ref[["DMS_id", "UniProt_ID", "taxon", "MSA_Neff_L", "MSA_N_eff", "MSA_num_seqs",
            "MSA_Neff_L_category", "seq_len", "coarse_selection_type"]]
tidy = tidy.merge(meta, on="DMS_id", how="left")
qlab = ["Q1 (lowest Neff/L)", "Q2", "Q3", "Q4 (highest Neff/L)"]
meta = meta.assign(Neff_L_quartile=pd.qcut(meta["MSA_Neff_L"], 4, labels=qlab))
tidy = tidy.merge(meta[["DMS_id", "Neff_L_quartile"]], on="DMS_id")
tidy.to_csv(os.path.join(R, "per_assay_per_model_spearman.csv"), index=False)

W = tidy.pivot(index="DMS_id", columns="model", values="spearman")[ALL]
W = W.join(meta.set_index("DMS_id"))

# ---- cross-check against official ProteinGym DMS-level table
off = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions_Spearman_DMS_level.csv")).set_index("DMS ID")
offmap = {"ESM2_8M": "ESM2 (8M)", "ESM2_35M": "ESM2 (35M)", "ESM2_150M": "ESM2 (150M)", "ESM2_650M": "ESM2 (650M)",
          "ESM2_3B": "ESM2 (3B)", "ESM2_15B": "ESM2 (15B)", "Progen2_small": "Progen2 S", "Progen2_medium": "Progen2 M",
          "Progen2_base": "Progen2 Base", "Progen2_large": "Progen2 L", "Progen2_xlarge": "Progen2 XL"}
chk = []
for m, o in offmap.items():
    d = (W[m] - off.loc[W.index, o]).abs()
    chk.append({"model": m, "max_abs_diff_vs_official": d.max(), "mean_abs_diff": d.mean()})
pd.DataFrame(chk).to_csv(os.path.join(R, "crosscheck_vs_official_DMS_level.csv"), index=False)


def proteingym_agg(df, m):
    """Official ProteinGym aggregation: mean over assays within UniProt_ID x coarse_selection_type,
    then mean within coarse_selection_type, then mean across types."""
    a = df.groupby(["coarse_selection_type", "UniProt_ID"])[m].mean()
    return a.groupby(level=0).mean().mean()


def boot_summary(df, models, labels, group_name, group_value):
    X = df[models].to_numpy()
    n = len(X)
    idx = rng.integers(0, n, size=(B, n))
    bm = X[idx].mean(axis=1)               # B x M (paired across models)
    bmed = np.median(X[idx], axis=1)
    argmax = bm.argmax(axis=1)
    out = []
    mean = X.mean(0); med = np.median(X, 0)
    for j, (m, lab) in enumerate(zip(models, labels)):
        out.append({"group": group_name, "stratum": group_value, "n_assays": n, "model": m,
                    "label": lab.replace("\n", " "),
                    "mean": mean[j], "mean_lo": np.percentile(bm[:, j], 2.5), "mean_hi": np.percentile(bm[:, j], 97.5),
                    "median": med[j], "median_lo": np.percentile(bmed[:, j], 2.5), "median_hi": np.percentile(bmed[:, j], 97.5),
                    "p_boot_argmax_mean": (argmax == j).mean()})
    res = pd.DataFrame(out)
    pk = int(np.argmax(mean))
    # paired contrast: peak-model mean minus largest-model mean
    contrast = bm[:, pk] - bm[:, -1]
    summ = {"group": group_name, "stratum": group_value, "n_assays": n,
            "peak_model_mean": models[pk], "peak_mean": mean[pk],
            "peak_model_median": models[int(np.argmax(med))],
            "boot_modal_peak": models[np.bincount(argmax, minlength=len(models)).argmax()],
            "p_boot_peak_is_point_peak": (argmax == pk).mean(),
            "boot_peak_index_2.5pct": int(np.percentile(argmax, 2.5)), "boot_peak_index_97.5pct": int(np.percentile(argmax, 97.5)),
            "largest_model": models[-1], "largest_mean": mean[-1],
            "peak_minus_largest": mean[pk] - mean[-1],
            "peak_minus_largest_lo": np.percentile(contrast, 2.5), "peak_minus_largest_hi": np.percentile(contrast, 97.5),
            "peak_model_PG_agg": models[int(np.argmax([proteingym_agg(df, m) for m in models]))] if len(df) > 20 else ""}
    return res, summ, argmax

curves, peaks, argmaxes = [], [], {}
for fam, (models, labels) in FAM.items():
    c, s, a = boot_summary(W, models, labels, "all", "all"); c["family"] = fam; s["family"] = fam
    s["proteingym_style_agg"] = "; ".join(f"{m}={proteingym_agg(W, m):.4f}" for m in models)
    curves.append(c); peaks.append(s)
    for col, grp in [("Neff_L_quartile", "MSA_Neff_L_quartile"), ("MSA_Neff_L_category", "MSA_Neff_L_category"), ("taxon", "taxon")]:
        for val, sub in W.groupby(col, observed=True):
            c, s, a = boot_summary(sub, models, labels, grp, str(val)); c["family"] = fam; s["family"] = fam
            curves.append(c); peaks.append(s); argmaxes[(fam, grp, str(val))] = a

curves = pd.concat(curves); peaks = pd.DataFrame(peaks)

# ---- quartile edges and Q1 vs Q4 bootstrap difference in peak index
edges = pd.qcut(meta["MSA_Neff_L"], 4, retbins=True)[1]
for fam in FAM:
    a1 = argmaxes[(fam, "MSA_Neff_L_quartile", qlab[0])]; a4 = argmaxes[(fam, "MSA_Neff_L_quartile", qlab[3])]
    d = a4 - a1  # independent bootstrap draws per quartile
    peaks.loc[(peaks.family == fam) & (peaks.group == "all"), "Q4_minus_Q1_peak_index_boot_2.5_50_97.5"] = \
        f"{np.percentile(d, 2.5):.0f} / {np.percentile(d, 50):.0f} / {np.percentile(d, 97.5):.0f}"

# ---- per-assay covariate correlation: does (largest - peak-of-family) depend on Neff/L?
from scipy.stats import spearmanr as sr
cov_rows = []
for fam, (models, _) in FAM.items():
    for a, b in [(models[-1], models[3] if fam == "ESM2" else models[2]), (models[-1], models[0])]:
        diff = W[a] - W[b]
        for cv in ["MSA_Neff_L", "MSA_N_eff", "MSA_num_seqs", "seq_len"]:
            r = sr(np.log10(W[cv].astype(float)), diff)
            cov_rows.append({"family": fam, "contrast": f"{a} - {b}", "covariate": f"log10({cv})",
                             "spearman_rho": r.statistic, "p_value": r.pvalue, "n_assays": len(W)})
    pa = W[models].to_numpy().argmax(1)
    r = sr(np.log10(W["MSA_Neff_L"]), pa)
    cov_rows.append({"family": fam, "contrast": "per-assay argmax size index", "covariate": "log10(MSA_Neff_L)",
                     "spearman_rho": r.statistic, "p_value": r.pvalue, "n_assays": len(W)})
covdf = pd.DataFrame(cov_rows)

curves.to_csv(os.path.join(R, "stratified_curves_with_bootstrap_CI.csv"), index=False)
peaks.to_csv(os.path.join(R, "stratified_peaks_summary.csv"), index=False)
covdf.to_csv(os.path.join(R, "per_assay_contrast_vs_covariates.csv"), index=False)
pd.DataFrame({"quartile": qlab, "Neff_L_lo": edges[:-1], "Neff_L_hi": edges[1:],
              "n_assays": meta["Neff_L_quartile"].value_counts().reindex(qlab).values}).to_csv(
    os.path.join(R, "Neff_L_quartile_edges.csv"), index=False)

# ---- plots
def plot(fam, group, fname, title):
    models, labels = FAM[fam]
    sub = curves[(curves.family == fam) & (curves.group == group)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for stat, ax in zip(["mean", "median"], axes):
        for k, (val, g) in enumerate(sub.groupby("stratum", sort=False)):
            x = np.arange(len(models)) + (k - 1.5) * 0.04
            ax.errorbar(x, g[stat], yerr=[g[stat] - g[stat + "_lo"], g[stat + "_hi"] - g[stat]],
                        marker="o", capsize=3, label=f"{val} (n={g.n_assays.iloc[0]})")
        ax.set_xticks(range(len(models))); ax.set_xticklabels(labels)
        ax.set_ylabel(f"{stat} Spearman across assays"); ax.set_title(f"{stat}"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title + " — 95% bootstrap CI over assays")
    fig.tight_layout(); fig.savefig(os.path.join(P, fname), dpi=150); plt.close(fig)

for fam in FAM:
    plot(fam, "all", f"{fam}_aggregate.png", f"{fam}: zero-shot Spearman vs size, all 217 assays")
    plot(fam, "MSA_Neff_L_quartile", f"{fam}_by_Neff_L_quartile.png", f"{fam}: by MSA_Neff_L quartile")
    plot(fam, "MSA_Neff_L_category", f"{fam}_by_Neff_L_category.png", f"{fam}: by ProteinGym MSA_Neff_L_category")
    plot(fam, "taxon", f"{fam}_by_taxon.png", f"{fam}: by taxon")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(pd.DataFrame(chk).to_string(index=False))
print(curves[curves.group == "all"][["family", "label", "n_assays", "mean", "mean_lo", "mean_hi", "median", "median_lo", "median_hi", "p_boot_argmax_mean"]].round(4).to_string(index=False))
print(peaks.round(4).to_string(index=False))
print(covdf.round(4).to_string(index=False))
print(pd.read_csv(os.path.join(R, "Neff_L_quartile_edges.csv")).to_string(index=False))

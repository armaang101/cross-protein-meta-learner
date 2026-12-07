# Measured a(k) and b(k) at the variant level (ESM-2)

**Setup**
- Data: 216 assays, 1,928,805 variants. The file's 2.47M rows include the dropped SPG1 assay, which alone has about 0.54M.
- Method: within each assay, each ESM-2 column was z-scored, then PCA was run on the 6×6 correlation matrix.
- Loading definition: loading = corr(size scores, PC score).
- Bootstrap: 2,000 assay resamples, seed 0.
- Script: `scripts/10_decomp.py`.
- Checks:
  - Per-size Spearman computed from the variants equals `per_assay_per_model_spearman.csv` to within 1e-6 (asserted).
  - Run twice; all 8 CSVs in `results/decomp/` are byte-identical.

## 1. Shared factor

| | 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|---|
| PC1 loading | 0.706 [0.673, 0.737] | 0.847 [0.825, 0.868] | **0.930 [0.923, 0.936]** | 0.923 [0.908, 0.934] | 0.893 [0.878, 0.905] | 0.828 [0.809, 0.845] |

**Share of variance per component**
- PC1: 75.7% [74.2, 77.1]
- PC2: 15.3% [14.3, 16.4]
- PC3–PC6: 4.5% [4.2, 4.8], 2.2% [2.0, 2.4], 1.4% [1.3, 1.6], 0.9% [0.8, 1.0]

**Median pairwise correlation between sizes:** 0.73 [0.70, 0.76] overall.
- Q1: 0.69 [0.60, 0.75]
- Q2: 0.66 [0.61, 0.70]
- Q3: 0.77 [0.74, 0.80]
- Q4: 0.80 [0.73, 0.87]

**Verdict:**
- A strong shared factor exists: three quarters of the variance.
- But the loadings rise to a peak at 150M and then fall at 3B and 15B, rather than rising and saturating.

## 2. Is PC1 the fitness signal? (Spearman with DMS_score, mean over assays)

| | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 |
|---|---|---|---|---|---|---|
| mean ρ | **0.441 [0.415, 0.467]** | +0.127 [+0.105, +0.150] | −0.011 [−0.028, +0.005] | −0.009 [−0.022, +0.004] | +0.005 [−0.007, +0.016] | +0.005 [−0.005, +0.015] |
| mean \|ρ\| | 0.442 [0.416, 0.468] | 0.175 [0.160, 0.193] | 0.095 [0.085, 0.107] | 0.067 [0.059, 0.076] | 0.062 [0.055, 0.070] | 0.056 [0.050, 0.063] |
| assays where \|ρ\| exceeds PC1's | n/a | 36 | 18 | 12 | 11 | 12 |

**Assays where any of PC2–PC6 beats PC1: 41 of 216, or 19% [14, 24].** PC2 is a small-vs-large contrast, with its sign set so the 15B end is positive.

**Verdict: partly.** PC1 carries most of the fitness signal, but not "nearly all".
- PC2 carries a consistent positive signal (+0.13): the direction where the larger models depart from the smaller ones tracks fitness.

## 3. Measured a(k): fits to the six mean PC1 loadings

| fit | parameters | R² [CI] | residuals 8M / 35M / 150M / 650M / 3B / 15B |
|---|---|---|---|
| **A·k/(1+k)** | A = 0.897 [0.885, 0.907], c0 = 2.1M [1.6M, 2.7M] | **0.78 [0.66, 0.85]** | −0.005 / +0.001 / +0.046 / +0.029 / −0.003 / **−0.068** |
| straight line in log10 c | slope +0.032 per decade [+0.020, +0.043] | 0.21 [0.11, 0.31] | −0.098 / +0.024 / +0.086 / +0.059 / +0.008 / −0.079 |
| constant | 0.855 [0.844, 0.865] | 0 | −0.149 / −0.007 / +0.075 / +0.068 / +0.038 / −0.026 |

How the fitted and measured curves behave:
- The saturating fit beats the line in 100% of resamples.
- The fitted curve already gives 79% of A at 8M and 99.99% at 15B.
- The measured 15B − 3B difference is −0.064 [−0.077, −0.053], and 15B − 650M is −0.094 [−0.109, −0.081].

**Verdict: no, the shape does not match.**
- Saturation is visible early: the loading is flat or peaked by 150M.
- The measured loading then declines, which k/(1+k) cannot represent.

**Sensitivity check (my addition, not in the brief).** On unstandardised scores (covariance PCA, each assay divided by its mean loading), the loadings rise and flatten:

| | 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|---|
| loading | 0.41 [0.37, 0.44] | 0.65 [0.60, 0.68] | 0.95 [0.91, 0.98] | 1.25 [1.22, 1.29] | 1.38 [1.35, 1.42] | 1.37 [1.32, 1.43] |

- 15B − 3B: −0.010 [−0.064, +0.048]
- Saturating fit: R² 0.94 [0.92, 0.96], c0 = 36M [28M, 45M]
- Straight line: R² 0.92 [0.89, 0.95]; the saturating fit wins in 85% of resamples
- Here the assumed shape roughly holds. The z-scored decline comes from the larger models' extra size-specific variance.

## 4. Measured b(k): SD of the size-specific residual after removing PC1

| | 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|---|
| residual SD | 0.629 [0.601, 0.658] | 0.468 [0.443, 0.495] | 0.347 [0.333, 0.362] | 0.349 [0.333, 0.368] | 0.418 [0.400, 0.437] | 0.519 [0.497, 0.541] |
| Spearman(residual, DMS) | −0.131 [−0.152, −0.111] | −0.085 [−0.106, −0.064] | −0.009 [−0.027, +0.010] | +0.073 [+0.055, +0.091] | +0.070 [+0.050, +0.091] | +0.081 [+0.059, +0.102] |

**Power-law fits**
- b = λ·k^β over all six sizes: λ = 0.54 [0.50, 0.57], **β = −0.034 [−0.048, −0.020]**, R² 0.13 [0.05, 0.22].
- On the rising arm only (650M to 15B): β = +0.127 [+0.113, +0.140].
- On covariance-PCA scores: β = +0.025 [+0.018, +0.031] over all sizes, +0.097 [+0.083, +0.112] on the rising arm.

**Comparison with v3:** v3 fitted β = 0.54 [0.02, 2.00].
- The six-size β is negative and lies outside v3's CI.
- The rising-arm β falls inside v3's very wide CI but is about 4× smaller than v3's point estimate.

**Verdict: no.**
- The residual is U-shaped, not a growing power law: high at 8M (noise-like), lowest at 150M–650M, growing again to 15B.
- It grows much more slowly than v3 implies.
- The large models' own components carry a small positive fitness signal (+0.07 to +0.08). The model assumes the memorized part carries none.

## 5. Dependence on depth (Q4 − Q1, plus per-quartile fits)

**PC1 loading, Q4 − Q1**

| 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|
| −0.089 [−0.186, +0.001] | +0.058 [+0.002, +0.113] | +0.026 [+0.007, +0.047] | +0.035 [+0.009, +0.063] | +0.048 [+0.018, +0.081] | **+0.098 [+0.049, +0.148]** |

**Residual SD, Q4 − Q1**

| 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|
| +0.076 [−0.003, +0.157] | −0.079 [−0.151, −0.005] | −0.059 [−0.105, −0.015] | −0.063 [−0.113, −0.015] | −0.083 [−0.136, −0.031] | **−0.138 [−0.199, −0.075]** |

**Per-quartile fits**

| | Q1 | Q2 | Q3 | Q4 | Q4 − Q1 |
|---|---|---|---|---|---|
| c0 of k/(1+k) | 0.98M [0.37M, 1.7M] | 3.0M [1.8M, 4.7M] | 1.9M [1.2M, 3.0M] | 2.7M [1.7M, 4.2M] | ln c0 +1.01 [+0.26, +2.07] |
| R² of k/(1+k) | 0.32 [0.05, 0.62] | 0.86 [0.64, 0.93] | 0.79 [0.57, 0.89] | 0.88 [0.77, 0.93] | +0.56 [+0.23, +0.83] |
| β (all six sizes) | +0.004 [−0.023, +0.034] | −0.052 [−0.082, −0.024] | −0.035 [−0.057, −0.013] | −0.057 [−0.084, −0.035] | −0.061 [−0.100, −0.025] |

All per-quartile CIs are in `task3_4_fits.csv`.

**Variance outside PC1**
- By quartile: 0.268 [0.236, 0.300] / 0.286 [0.257, 0.315] / 0.209 [0.187, 0.230] / 0.211 [0.185, 0.237].
- Q4 − Q1 = **−0.057 [−0.099, −0.013]**; slope −0.020 per decade of Neff_L [−0.033, −0.007].
- Outside PC1 + PC2: Q4 − Q1 = −0.014 [−0.031, +0.004].

**Verdict:**
- Noise falls with depth: yes. The variance outside the shared factor drops with depth.
- a(k) and b(k) unchanged across depth: no. Deeper assays load more on PC1 and have smaller residuals at every size from 35M up, and the curve shapes differ.
- The 15B decline in loading is strongest in shallow assays (Q1: 0.911 at 650M → 0.771 at 15B).
- Under z-scoring, part of this difference is the depth-dependent noise itself (see Blockers).

## 6. Check against the assay-level Spearman (1,296 assay × size pairs)

| prediction of per-size Spearman | Pearson r | MAE | best size matches actual |
|---|---|---|---|
| per-assay loading × ρ(PC1, DMS) (fitness only through the shared factor) | 0.891 [0.864, 0.911] | 0.070 [0.064, 0.077] | 25% |
| quartile-mean loading × ρ(PC1, DMS) | 0.833 [0.796, 0.862] | 0.081 [0.074, 0.088] | 20% |
| fitted A·k/(1+k) × ρ(PC1, DMS) | 0.829 [0.792, 0.859] | 0.083 [0.077, 0.091] | 28% |
| full reconstruction: loading·ρ(PC1) + residual SD·ρ(residual) (pipeline check) | 0.996 [0.995, 0.997] | 0.014 [0.013, 0.015] | 85% |

**Verdict:**
- The variant-level decomposition reproduces the assay-level numbers (r = 0.996).
- The model's version, where fitness reaches the scores only through the shared factor, gets the overall level right (r = 0.89) but finds the best size in only a quarter of assays.
- Which size is best depends on fitness signal in the size-specific components, which the model assumes is zero.

## Blockers

- **PCA assumes one shared factor, and component signs are arbitrary.**
  - Signs were fixed by convention: PC1 loadings sum positive; PC2 has its 15B end positive; PC3–PC6 have their largest loading positive.
  - The single-factor assumption is strained: PC2 holds 15% of the variance and a consistent fitness signal.
- **z-scoring confounds a with noise.**
  - With z-scored columns, a PC1 loading is corr(LLR_c, shared factor). In the model that is a/√(a² + b² + s), not a(k) up to one scale.
  - The residual SD is exactly √(1 − loading²) (asserted), so the measured b(k) is not independent of a(k).
  - The covariance-PCA sensitivity check (my addition, not in the brief) avoids this. It is dominated by the higher-variance models, and is normalised per assay.
- **b and noise are not separable.** Each size-specific residual contains both the memorized component and noise; nothing here splits them.
- **Small fits.** Each fit uses 6 points (3 for the rising-arm β), so R² values are fragile.

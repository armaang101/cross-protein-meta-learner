# IMLO shared-error report

## Frozen choices (written before any result existed)

**Data and reuse**
- `scripts/27_shared_error.py` imports `scripts/13_labelfree.py` read-only via importlib, with bytecode writing disabled. From it, the script uses `read_assay` (per-assay CSV from `raw/zero_shot_substitutions_scores.zip`), `rcorr`, `zscore` and `FAMILIES` (the 25-family map for the 95-model set).
- The 95 models and their order are the columns of `results/labelfree/per_assay_model_spearman.csv`; its index gives the 216 assays. `results/labelfree/inventory.csv` flags no model as flipped, so every score is used as is.
- **Residual correlation r** = partial Spearman between two models given the DMS ranks. The formula is the one in script 12 task 4 and script 13 pass 2:
  - Rank each model's scores and `DMS_score` (average ranks), and take the Pearson matrix Cm of those ranks.
  - With rv = each model's correlation with the DMS ranks: r_ij = (Cm_ij - rv_i rv_j) / sqrt((1 - rv_i^2)(1 - rv_j^2)).
  - All variants of each assay are used.
  - The formula is re-typed in script 27, because script 12 and 13 compute it inline inside their workers. It is asserted equal to script 13's `pass2` `res_corr` on three small assays before the main pass.
- **Six families and checkpoint map:** `results/crossfam/param_counts.csv`, giving 28 checkpoints: ESM-2 (6), ProGen2 (5), ProGen3 (6), RITA (4), CARP (4), Tranception-noR (3). Each checkpoint maps to its 95-model column in script 13's family order. Within a family, checkpoints are ordered as in `param_counts.csv` (by size; ProGen2 M before Base).
- Every CSV is read with `float_precision="round_trip"`.
- **Bootstrap:** 2,000 UniProt-clustered resamples, seeded from `np.random.SeedSequence(0)` children. Each resample draws UniProt IDs (from `raw/DMS_substitutions.csv`) with replacement and keeps all of their assays; CIs are 2.5/97.5 percentiles. A median over assays inside a resample is taken over the resampled multiset of assays.
- Two from-scratch runs, md5 of every CSV compared. CPU, 2 worker processes with 1 BLAS thread each.

**Task 1**
- **Pair r** = median over the 216 assays of the per-assay r, with a clustered CI (378 pairs among the 28 checkpoints).
- **Adjacent steps** are the 23 rows of `results/crossfam/task1_adjacent_pairs.csv`, including all 6 ProGen2 rows (S→M, S→Base, M→Base, M→L, Base→L, L→XL). Each row gets the pair r of its two checkpoints next to that file's `mean_diff` (the crossfam report's mean paired Spearman gain, computed over 217 assays there).
- **Within-family vs cross-family:**
  - The within statistic is the median of pair r over the 75 within-family pairs. The cross statistic is the median over the 303 cross-family pairs. Within minus cross is also reported.
  - All three are recomputed inside each resample for their CIs.
- **Largest checkpoints:** pair r for the 15 pairs among ESM2_15B, ProGen2_XL, ProGen3_3B, RITA_XL, CARP_640M and Tranception_L.
- **G12 statistic, per family:**
  - Median of pair r over that family's within pairs, minus the median of pair r over all pairs linking one of its checkpoints to a checkpoint of the other five families.
  - The family counts toward G12 if the point estimate is > 0. The CI of the difference is reported, but the gate is the point-estimate count, as the brief calls it descriptive.
  - ESM-2 650M vs 15B pair r is reported separately next to the earlier 0.777 (script 12, assay-resample CI).

**Task 2**
- For every pair of the 28 checkpoints (75 within, 303 cross) and every assay:
  - u_i = z-scored average ranks of model i.
  - Observed = Spearman(u_i + u_j, DMS).
  - Implied = (rho_i + rho_j) / sqrt(2 (1 + R_ij)), where rho_i is model i's Spearman with DMS. R_ij is the raw model-model rank correlation, computed from (rho_i, rho_j, r_ij) as R_ij = rho_i rho_j + r_ij sqrt((1 - rho_i^2)(1 - rho_j^2)).
- Reported:
  - mean |observed - implied| over assays and pairs (within, cross, all) and its maximum;
  - the same for Pearson(u_i + u_j, DMS ranks), which is the exact identity and must be about 1e-12 or smaller (the code check).
- Any Spearman gap left after the Pearson check passes comes from re-ranking the average (and ties), not from a bug. The report says which.
- **Ceiling:** rho_inf = rho / sqrt(rho^2 + (1 - rho^2) r).
  - rho = mean of the six family-best mean Spearmans. The family best is the checkpoint with the highest mean Spearman over the 216 assays.
  - r = the median within-family r, and separately the median cross-family r, both from Task 1.
  - Plug-in on aggregate values, as the brief writes it.

**Task 3 (95 models, 25-family map)**
- Mean single-model rho = mean over assays of the per-assay mean Spearman of the 95 models.
- Mean pairwise r for all 4,465 pairs, cross-family pairs and within-family pairs = mean over assays of the per-assay mean over those pairs, each with a clustered CI.
- Ceiling: the formula above with mean rho and the all-pairs mean r (primary), plus the within- and cross-family r for reference.
  - Also reported is the same formula's prediction for a finite average of m = 95 models: rho_m = rho / sqrt(rho^2 + (1 - rho^2)(r + (1 - r)/m)).
  - Also reported is the per-assay version (formula applied per assay, then averaged), since the formula is non-linear.
- Observed comparisons, read from earlier outputs (not recomputed):
  - plain average 0.5220 and spectral 0.5267 (script 13 `task1_4_heldout.csv`);
  - best single model chosen on training folds, 0.5349 (same file);
  - labeled B2 at k = 48 under random splits, 0.6237 (script 26 `sparse_stack.csv`; the brief quotes 0.6234);
  - B2 under blocked splits, 0.5798 (script 26 `blocked_splits.csv`).
- No gate, no causal claim.

**Gate (copied unchanged from the brief)**

GATE G12 (frozen, descriptive count): for each family, the median within-family r exceeds the median r to checkpoints of the other five families. Report the count out of 6, and for ESM-2 650M vs 15B separately (0.777 earlier).

---

**G12: 6 of 6.** In every family, the median within-family r is higher than the median r to the other five families. ESM-2 650M vs 15B: r = 0.7769 [0.7537, 0.8032], matching the earlier 0.777.

r is consistent with the plateau story, but it does not prove why a larger model fails to help. Nothing here is a causal test.

## Reproducibility and checks

- Two from-scratch runs; all five CSVs are md5-identical. Each run takes about 75 s on 2 workers.

| file | md5 |
|---|---|
| adjacent_steps.csv | 0841021cb1c4e227c12e40fc2a9910b7 |
| ceiling.csv | db5435afe08f3ed6717a5d01b8776b2d |
| ensemble_identity_check.csv | e98722d4002a7e8102137128aa0773ce |
| pair_residual_corr.csv | b94cd9547156135a155eb9dd5460e4f5 |
| within_vs_cross.csv | 13d3bd55056fa1a295ea48cdd51d99e7 |

- **r matches script 13.** On A0A140D2T1_ZIKV_Sourisseau_2019, A0A192B1T2_9HIV1_Haddox_2018 and A0A1I9GEU1_NEIME_Kennouche_2019, script 27's r equals script 13 `pass2` `res_corr` exactly (max difference 0.0).
- **Per-model Spearmans match script 13.** All 95 models' Spearmans equal `results/labelfree/per_assay_model_spearman.csv` exactly.

## Task 1: residual correlation inside and across families (216 assays)

**Within vs cross (all pairs among the 28 checkpoints)**

| quantity | pairs | median r [CI] |
|---|---|---|
| within-family pairs | 55 | 0.7828 [0.7625, 0.7997] |
| cross-family pairs | 323 | 0.6383 [0.6207, 0.6591] |
| within minus cross | | +0.1445 [+0.1243, +0.1604] |

**G12 by family**

| family | median within-family r | median r to the other five | within minus to-others |
|---|---|---|---|
| ESM-2 | 0.6768 [0.6342, 0.7257] | 0.6045 [0.5763, 0.6204] | +0.0723 [+0.0405, +0.1236] |
| ProGen2 | 0.8182 [0.8004, 0.8273] | 0.6916 [0.6695, 0.7104] | +0.1266 [+0.1082, +0.1455] |
| ProGen3 | 0.7855 [0.7598, 0.8005] | 0.6712 [0.6467, 0.6901] | +0.1142 [+0.0900, +0.1374] |
| RITA | 0.8086 [0.7911, 0.8257] | 0.6834 [0.6551, 0.7050] | +0.1251 [+0.1095, +0.1486] |
| CARP | 0.6732 [0.6307, 0.7119] | 0.6046 [0.5757, 0.6250] | +0.0686 [+0.0294, +0.1116] |
| Tranception-noR | 0.8024 [0.7777, 0.8145] | 0.6914 [0.6575, 0.7110] | +0.1110 [+0.0935, +0.1352] |

All six differences are positive, and every CI excludes 0.

**Adjacent checkpoints** (r = median over assays [clustered CI]; gain = crossfam `task1_adjacent_pairs.csv` mean paired Spearman gain [CI], 217 assays there)

| family | step | r | gain |
|---|---|---|---|
| ESM-2 | 8M → 35M | 0.8437 [0.7898, 0.8835] | +0.1132 [+0.0927, +0.1348] |
| ESM-2 | 35M → 150M | 0.8513 [0.8261, 0.8683] | +0.0817 [+0.0652, +0.0999] |
| ESM-2 | 150M → 650M | 0.8407 [0.8098, 0.8609] | +0.0377 [+0.0254, +0.0502] |
| ESM-2 | 650M → 3B | 0.8647 [0.8472, 0.8760] | -0.0061 [-0.0161, +0.0047] |
| ESM-2 | 3B → 15B | 0.8352 [0.8135, 0.8523] | -0.0069 [-0.0154, +0.0021] |
| ProGen2 | S → M | 0.7904 [0.7608, 0.8139] | +0.0477 [+0.0347, +0.0609] |
| ProGen2 | S → Base | 0.7800 [0.7311, 0.8030] | +0.0447 [+0.0293, +0.0600] |
| ProGen2 | M → Base (same size) | 0.8857 [0.8763, 0.8950] | -0.0030 [-0.0130, +0.0061] |
| ProGen2 | M → L | 0.8911 [0.8814, 0.8983] | +0.0004 [-0.0078, +0.0095] |
| ProGen2 | Base → L | 0.8727 [0.8621, 0.8800] | +0.0034 [-0.0073, +0.0150] |
| ProGen2 | L → XL | 0.8212 [0.8045, 0.8321] | +0.0133 [-0.0015, +0.0276] |
| ProGen3 | 112m → 219m | 0.8196 [0.8042, 0.8395] | +0.0453 [+0.0343, +0.0572] |
| ProGen3 | 219m → 339m | 0.8433 [0.8318, 0.8527] | +0.0310 [+0.0211, +0.0421] |
| ProGen3 | 339m → 762m | 0.8407 [0.8268, 0.8536] | +0.0264 [+0.0148, +0.0377] |
| ProGen3 | 762m → 1B | 0.8369 [0.8170, 0.8513] | +0.0274 [+0.0173, +0.0385] |
| ProGen3 | 1B → 3B | 0.8517 [0.8386, 0.8612] | +0.0083 [+0.0002, +0.0160] |
| RITA | S → M | 0.7944 [0.7764, 0.8153] | +0.0518 [+0.0375, +0.0667] |
| RITA | M → L | 0.8596 [0.8417, 0.8704] | +0.0145 [+0.0049, +0.0250] |
| RITA | L → XL | 0.8746 [0.8666, 0.8821] | +0.0072 [-0.0002, +0.0153] |
| CARP | 600K → 38M | 0.6980 [0.6199, 0.7783] | +0.1785 [+0.1548, +0.2043] |
| CARP | 38M → 76M | 0.8519 [0.8315, 0.8688] | +0.0562 [+0.0443, +0.0687] |
| CARP | 76M → 640M | 0.7627 [0.7349, 0.7821] | +0.0632 [+0.0455, +0.0814] |
| Tranception-noR | S → M | 0.8024 [0.7779, 0.8195] | +0.0551 [+0.0424, +0.0684] |
| Tranception-noR | M → L | 0.8073 [0.7866, 0.8254] | +0.0293 [+0.0153, +0.0449] |

Descriptive only:
- Steps with r above about 0.86 all have small gains (≤ +0.015).
- High r alone does not mark a plateau: ESM-2 8M → 35M (r 0.844) gains +0.113, while ESM-2 3B → 15B (r 0.835) gains nothing.
- r is consistent with the plateau story but does not separate plateau steps from productive ones on its own.
- Figure: `plots/shared_error/adjacent_gain_vs_r.png`.

**Largest checkpoints of each family** (pair r [CI])

| | ProGen2_XL | ProGen3_3B | RITA_XL | CARP_640M | Tranception_L |
|---|---|---|---|---|---|
| ESM2_15B | 0.6183 [0.5900, 0.6401] | 0.6134 [0.5834, 0.6304] | 0.5969 [0.5693, 0.6134] | 0.6465 [0.6023, 0.6850] | 0.5823 [0.5630, 0.6056] |
| ProGen2_XL | | 0.8066 [0.7892, 0.8192] | 0.8163 [0.8040, 0.8281] | 0.6188 [0.5920, 0.6456] | 0.7758 [0.7621, 0.7960] |
| ProGen3_3B | | | 0.7882 [0.7690, 0.8102] | 0.6268 [0.5976, 0.6508] | 0.7866 [0.7695, 0.8054] |
| RITA_XL | | | | 0.6214 [0.5902, 0.6533] | 0.7882 [0.7712, 0.8009] |
| CARP_640M | | | | | 0.6116 [0.5805, 0.6368] |

- The four autoregressive families (ProGen2, ProGen3, RITA, Tranception) share errors across family lines almost as much as within one: their largest checkpoints have r 0.776–0.816 with each other.
- ESM-2 and CARP (masked or convolutional) have r 0.58–0.65 with everyone.
- The heatmap shows the same block: `plots/shared_error/residual_corr_heatmap.png`.

## Task 2: ensemble algebra check

| pairs | assay×pair cases | mean \|Spearman obs - implied\| | max | mean signed | mean \|Pearson obs - implied\| | max |
|---|---|---|---|---|---|---|
| within-family (55) | 11,880 | 0.00262 | 0.0442 | -0.00160 | 4.3e-17 | 1.1e-15 |
| cross-family (323) | 69,768 | 0.00325 | 0.0492 | -0.00209 | 4.3e-17 | 8.9e-16 |
| all (378) | 81,648 | 0.00316 | 0.0492 | -0.00202 | 4.3e-17 | 1.1e-15 |

- **The identity holds exactly.** For Pearson of the averaged rank scores, the implied value matches to about 1e-15. The reconstruction of the raw model-model correlation from (rho_i, rho_j, r_ij) is also exact (max 1.1e-15). There is no bug.
- **The Spearman gap is a re-ranking effect, not a bug and not ties.**
  - The average Spearman gap is small (0.003), with a maximum of 0.049.
  - It comes from re-ranking the averaged scores before correlating: the Spearman of a sum is not the Pearson of the sum.
  - The worst case (HECD1_HUMAN_Tsuboyama_2023_3DKM, ESM2_15B + RITA_M, n = 5,586) has no tied DMS scores and only one tied model score, so ties do not explain it.
  - The observed Spearman is on average slightly below the implied value (-0.002).

**Ceiling (plug-in, six-family set)**

| quantity | value |
|---|---|
| mean rho of the six family bests (ESM2_650M, ProGen2_XL, ProGen3_3B, RITA_XL, CARP_640M, Tranception_L) | 0.4028 |
| median within-family r | 0.7828 |
| median cross-family r | 0.6383 |
| rho_inf with within-family r | 0.4453 |
| rho_inf with cross-family r | 0.4825 |

Averaging models whose errors correlate like cross-family pairs raises the formula's limit from 0.403 to 0.483. Within-family pairs raise it only to 0.445.

## Task 3: label-free ceiling vs labeled stack (95 models, 216 assays)

| quantity | estimate [CI] |
|---|---|
| mean single-model rho | 0.4068 [0.3870, 0.4262] |
| mean pairwise r, all 4,465 pairs | 0.5320 [0.5177, 0.5472] |
| mean pairwise r, cross-family (4,244) | 0.5211 [0.5064, 0.5367] |
| mean pairwise r, within-family (221) | 0.7419 [0.7339, 0.7501] |
| **rho_inf, plug-in with all-pairs r (primary)** | **0.5210 [0.4985, 0.5424]** |
| rho at m = 95, plug-in with all-pairs r | 0.5193 [0.4967, 0.5406] |
| rho_inf, plug-in with cross-family r | 0.5250 |
| rho_inf, plug-in with within-family r | 0.4592 |
| rho_inf per assay, then averaged | 0.5153 [0.4931, 0.5370] |
| rho at m = 95 per assay, then averaged | 0.5136 [0.4913, 0.5352] |
| observed: plain average of 95 (script 13) | 0.5220 [0.5018, 0.5418] |
| observed: spectral weights (script 13) | 0.5267 [0.5067, 0.5469] |
| observed: best single model, chosen on training folds (script 13) | 0.5349 [0.5133, 0.5550] |
| observed: labeled B2 ridge, k = 48, random splits (script 26) | 0.6237 [0.6027, 0.6458] |
| observed: labeled B2 ridge, k = 48, blocked splits (script 26) | 0.5798 [0.5578, 0.6011] |

**Plain statement.** The label-free ensembles sit at the formula's ceiling:
- The plain average (0.522) is within 0.001 of the plug-in rho_inf (0.521), and 0.003 above the m = 95 prediction (0.519).
- Spectral weighting (0.527) and the best single model (0.535) are slightly above it. The formula assumes equal rho and equal r for all models, which they are not, so a weighted rule or one strong model can beat it.
- The labeled stack is well above the ceiling: 0.624 under random splits and 0.580 under blocked splits.

This is a numerical comparison. It does not show that shared error is why label-free ensembles stop at about 0.52, nor why labels break that level. Those causal claims are left to the author.

## Deviations

1. **Pair counts in the frozen text were wrong.** The frozen choices said 75 within-family and 303 cross-family pairs. The correct counts for the 28 checkpoints are 55 and 323 (15 + 10 + 15 + 6 + 6 + 3 = 55 within). The code used every within-family pair as defined; only the numbers in the text were miscounted.
2. **The adjacent-step gains come from the crossfam run on 217 assays.** This report's r uses 216, because the assay with MSA_Neff_L = 0 is not in the 95-model set. The brief asked for the crossfam gains as given, so they were not recomputed.
3. **The scatter plot was changed after the first pair of runs.** Its three text annotations overlapped the points, so I removed them and ran both runs again. All five CSVs are byte-identical to the first pair (same md5s).
4. **Two extra ceiling rows.** Task 3 also reports the per-assay version and the finite m = 95 version. Both were stated in the frozen choices before the run. The primary ceiling is the plug-in rho_inf with the all-pairs r.
5. **Six-family best for ESM-2 is 650M, not 15B,** because 650M has the higher mean Spearman over the 216 assays.
6. **r is copied, not imported.** The formula is re-typed in script 27, because scripts 12 and 13 compute it inline. It was asserted equal to script 13 (difference 0.0).

# Training-free size-contrast score (ESM-2, transfer to ProGen2)

**Task 0 verdict: the gate passes.** PC1 + w·PC2, with w chosen on training folds, gives a mean held-out Spearman of **0.458 [0.432, 0.483]**, against **0.439** for 650M alone. Paired gain: **+0.019 [+0.012, +0.026]**. The CI excludes zero and the gain is above +0.01, so all tasks were run.

**But the gain is not specific to a contrast.** A plain blend, 0.55·z(650M) + 0.45·z(15B), does exactly as well: the difference is +0.000 [−0.005, +0.005]. On ProGen2, the PC2 term adds nothing.

**Setup**
- Data: 216 assays, 1,928,805 variants. Five-fold CV over assays, using the v2 folds.
- Per-assay PCA uses model scores only (z-scored per size, PCA code copied from `10_decomp.py`). PC scores are standardised to unit variance before being combined.
- Every w, λ, pair and S is chosen on the four training folds only.
- Bootstrap: 2,000 assay resamples, seed 0, folds held fixed.
- Script: `scripts/11_contrast.py`. Run twice; all 13 CSVs in `results/contrast/` are byte-identical.
- Checks (asserted):
  - Each size's Spearman matches `per_assay_per_model_spearman.csv` to 1e-6.
  - PC1's Spearman matches `10_decomp` to 1e-9.
  - The best rule, recomputed end to end from raw scores, matches for 5 assays.

## Task 1: candidate scores (held-out)

| rule | mean ρ [CI] | vs (a) 650M [CI] | sizes needed | params |
|---|---|---|---|---|
| (a) 650M alone | 0.439 [0.413, 0.466] | n/a | 650M | 0.65B |
| (b) 15B alone | 0.426 [0.402, 0.449] | −0.013 [−0.027, +0.001] | 15B | 15B |
| (c) uniform average of six | 0.438 [0.413, 0.463] | −0.001 [−0.009, +0.006] | all six | 18.8B |
| (d) PC1 alone | 0.441 [0.415, 0.467] | +0.002 [−0.005, +0.009] | all six | 18.8B |
| **(e) PC1 + w·PC2** | **0.458 [0.432, 0.483]** | **+0.019 [+0.012, +0.026]** | all six | 18.8B |
| (f) z(L) − λ·z(S) | 0.439 [0.413, 0.466] | −0.0003 [−0.0007, −0.0000] | 650M (+8M, 1 fold) | 0.66B |
| (g) z(650M) + w·(z(15B) − z(S)) | 0.457 [0.433, 0.482] | +0.018 [+0.012, +0.025] | 650M + 15B | 15.65B |
| (h) oracle best size per assay (upper bound) | 0.489 [0.465, 0.513] | +0.050 [+0.041, +0.060] | all six + labels | n/a |

**Verdict:** (e) and (g) tie for best, and (e) is reported as "best" below.
- (g) picks S = 650M in every fold, so it is just a 650M/15B blend, not a contrast.
- (f) picks pair 650M−8M with λ ≈ 0, so subtracting a smaller model never helps.
- Averaging all six sizes, or using PC1 alone, gives nothing.

## Task 2: stability (`plots/contrast/stability_curves.png`)

| fold | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| (e) w | 0.30 | 0.30 | 0.30 | 0.30 | 0.25 |
| (f) pair, λ | 650M−8M, 0.00 | 650M−8M, 0.00 | 650M−8M, 0.05 | 650M−8M, 0.00 | 650M−8M, 0.00 |
| (g) S, w | 650M, 0.45 | 650M, 0.45 | 650M, 0.45 | 650M, 0.40 | 650M, 0.45 |

Width of the optimum (held-out curve within 0.005 of its maximum):
- (e): w from 0.15 to 0.45, peak 0.458 at w = 0.30.
- (g): w from 0.25 to 0.65, peak 0.457 at w = 0.45.

**Verdict:** stable. Every fold picks the same structure, and each optimum is a broad plateau, not a knife-edge.

## Task 3: where (e) helps (paired gain vs 650M)

| group | gain [CI] | share of assays helped [CI] |
|---|---|---|
| all (216) | +0.019 [+0.012, +0.026] | 65% [59, 71] |
| Neff/L Q1 (lowest) / Q2 / Q3 / Q4 (highest) | **+0.042 [+0.027, +0.059]** / +0.014 [−0.001, +0.031] / +0.018 [+0.008, +0.027] / +0.001 [−0.012, +0.012] | 78% / 60% / 67% / 55% |
| Human / Eukaryote / Prokaryote / Virus | +0.021 [+0.010, +0.032] / +0.019 [+0.008, +0.032] / +0.011 [+0.001, +0.022] / +0.024 [−0.001, +0.052] | 63% / 73% / 61% / 71% |
| Activity / Binding / Expression / Organismal fitness / Stability | +0.022 [+0.011, +0.034] / +0.019 [−0.012, +0.052] / +0.027 [+0.007, +0.050] / +0.023 [+0.011, +0.035] / +0.009 [−0.004, +0.025] | 72% / 50% / 61% / 71% / 58% |

**Largest losses:**
- C6KNH7_9INFA_Lee_2018: −0.133
- RBP1_HUMAN_Tsuboyama_2023_2KWH: −0.124
- CAPSD_AAV2S_Sinai_2021: −0.093
- MYO3_YEAST_Tsuboyama_2023_2BTT: −0.090
- PIN1_HUMAN_Tsuboyama_2023_1I6C: −0.077

All assays are in `per_assay_heldout.csv`.

**Verdict:** the gain is concentrated in shallow assays and is about zero in the deepest quartile. It is positive in every taxon, and weakest for stability assays.

## Task 4: the honest comparison

**Leaderboard context (one line):** on the ProteinGym aggregation over these 216 assays, using the official DMS-level table already in `raw/` (not fetched), 650M scores 0.412 (45 of 97 models above it) and (e) scores 0.433 (31 above); the top model is AIDO Protein-RAG (16B) at 0.517.

| contrast | paired difference [CI] |
|---|---|
| (e) − (g): PC1 + w·PC2 vs the 650M/15B blend | +0.000 [−0.005, +0.005] |
| (e) − (d): PC2 term on top of PC1 | +0.017 [+0.011, +0.023] |
| (g) − (b): blend vs 15B alone | +0.032 [+0.023, +0.040] |

Compute is the sum of parameter counts per rule (Task 1 table): 650M alone 0.65B, blend 15.65B, PC1 + w·PC2 18.8B.

**Verdict:** yes, at a stated cost. For 15.65B parameters, 24× the cost of 650M alone, the 650M/15B blend beats the best single ESM-2 model (650M) by +0.018 [+0.012, +0.025]. PC1 + w·PC2 buys nothing more for its extra 3.2B parameters.

## Task 5: transfer to ProGen2 (ESM-2 fold recipes applied, no re-tuning)

| rule on the five ProGen2 sizes | mean ρ [CI] | vs base [CI] | vs xlarge [CI] | vs ProGen2 PC1 alone [CI] |
|---|---|---|---|---|
| base alone | 0.390 [0.365, 0.416] | n/a | −0.016 [−0.036, +0.001] | −0.025 [−0.033, −0.018] |
| xlarge alone | 0.406 [0.384, 0.427] | +0.016 [−0.001, +0.036] | n/a | −0.009 [−0.023, +0.007] |
| PC1 alone (w = 0) | 0.414 [0.391, 0.438] | +0.025 [+0.018, +0.033] | +0.009 [−0.007, +0.023] | n/a |
| **PC1 + w·PC2 (ESM w = 0.25–0.30)** | 0.411 [0.390, 0.434] | +0.022 [+0.011, +0.033] | +0.006 [−0.005, +0.015] | **−0.003 [−0.010, +0.004]** |
| contrast z(base) − λ·z(small) (λ = 0–0.05) | 0.389 [0.364, 0.415] | −0.000 [−0.001, −0.000] | −0.017 [−0.036, +0.001] | −0.025 [−0.034, −0.018] |
| blend z(base) + 0.40–0.45·(z(xlarge) − z(base)) | 0.416 [0.394, 0.438] | +0.026 [+0.018, +0.036] | +0.010 [−0.000, +0.020] | +0.001 [−0.006, +0.009] |

ProGen2's own best w would have been 0.10, giving 0.417. This is reported for reference only and was not used in any rule.

**Verdict: partly.**
- The ESM-2 recipe transfers without harm and beats ProGen2-base.
- It does not beat xlarge with a CI excluding zero.
- The PC2 term itself adds nothing on ProGen2 (−0.003). Its gain comes from PC1, i.e. ensembling sizes.
- So transfer gives no support for PC2 as a fitness direction in its own right.

## Blockers

- **Selection of "best".** "Best" is chosen among (b)–(g) on the same held-out means. (e) and (g) tie, so the conclusions do not depend on this choice.
- **What the CIs cover.** They resample assays with the folds fixed; fold-assignment variance is not included.
- **Scaling choices.** w is defined on unit-variance PC scores; on raw PC scores the w values would differ. Compute is counted in parameters, not FLOPs or wall-clock time.
- **ProGen2 size mapping.** Sizes were mapped to the nearest log parameter count: ≤150M → small, 650M → base, 3B → large, 15B → xlarge. Medium and base are both 764M.
- **One degenerate cell.** In SPG1_STRSG_Wu_2016, ProGen2-large and -xlarge scores are identical in the source file. Its constant xlarge − 1.0·large cell was set to ρ = 0. No fold chose that cell.
- **Leaderboard source.** The project cites no ProteinGym paper leaderboard values. The context line uses the local official table instead; drop it if only paper values are acceptable.
- **Not done:** multiple-testing correction across the Task 3 subgroups; any check of whether the 650M/15B blend weight depends on depth.

# IMLO forecast + plateau report

## Frozen choices (written before anything was computed)

**General**
- Assays: 217 for Tasks A–D. Task E needs log10 Neff_L, so it uses the 216 assays with MSA_Neff_L > 0, with quartile edges from `results/crossfam_depth/setup.csv`.
- Seed 0. 10,000 bootstrap resamples for every CI, as 2.5/97.5 percentiles. Clusters = `UniProt_ID` from `raw/DMS_substitutions.csv` (186 proteins).
- One process. The pipeline runs twice from scratch, and the md5 of every CSV is compared.
- The law, the fit routine and the LOFO routine are imported read-only from `scripts/21_crossfam.py` via importlib: `S`, `core`, `Spec`, `fit`, `lofo_one`, `LC`, `FAM_SL`, `FAMLIST`, `FAMS`, `Y`. Script 22 saves no fits. The saved LOFO predictions in `results/crossfam/task4_lofo_predictions.csv` (from 21's `lofo_one(MEAN, LC, 7)`) are compared with a fresh `lofo_one` call using the same seed. The re-run is used, and the report states whether it matched.
- Parameter counts: `used_c` / `LC` as in script 21 (non-embedding; ProGen3 total). ProGen2 M and Base are a replicate pair at the same c. Order is S, M, Base, L, XL, so ProGen2's "2 smallest" are S and M, and Base is predicted at M's size, exactly as in cross-family Task 4.

**Task A: replicate inventory and eps**
- Accepted: ProGen2 M vs Base. They have the same architecture and an identical non-embedding count, and differ in training recipe: context 1024 vs 2048, LR, warm-up, clipping, steps.
- Rejected, with reason:
  - ESM-1v seeds 1–5: the score table has only `ESM-1v (single)` and `ESM-1v (ensemble)`. The ensemble contains the single model, so the two are not independent.
  - `ESM-1b` vs `ESM-1v (single)`: same architecture and size, but different training corpus (UR50 vs UR90). That is not seed or recipe only. It is reported as an information-only sensitivity eps and is **not used** in any gate.
  - ESM-1b/1v vs ESM2 (650M): different architecture.
  - DeepSequence, EVE and MSA Transformer single vs ensemble: nested ensembles, and not single-sequence PLMs.
  - Tranception S/M/L with vs without retrieval, TranceptEVE: same weights with different inference, not a retrain.
  - S2F vs S2F-MSA, S3F vs S3F-MSA: inference-time MSA addition.
  - ProtSSN (k, h) grid at equal h: k changes the input graph, not the seed.
  - ProSST K: K changes the structure-token vocabulary (input).
  - xTrimoPGLM MLM vs CLM at 1B and 3B: different training objective.
  - MIF vs MIF-ST, Unirep vs evotuned: added pretraining or fine-tuning.
  - ESM-C, SaProt, other multi-size sets: different sizes.
- Per pair: per-assay difference (second minus first), its mean, its SD across assays, and a UniProt-clustered bootstrap CI [lo, hi].
- **eps = max over accepted pairs of max(|lo|, |hi|)**, the largest absolute CI bound. With one accepted pair, eps is set by ProGen2 M vs Base.

**Task B: forecast, leave one family out**
- Protocol = cross-family Task 4 via `lofo_one`. Shared parameters are fit on 5 families. The held-out c0 is fit on its 2 smallest checkpoints with A = 1. Predicted checkpoints = index >= 2 in the family order above.
- Baselines:
  - LL2 = line through the 2 smallest points in log10 c.
  - FLAT = the value at the 2nd-smallest checkpoint.
  - LLP = intercept from the held-out family's 2 points (line through their mean x and mean y), slope = mean of the 5 training families' slopes between their own 2 smallest checkpoints.
- Per family: RMSE over the predicted checkpoints, and signed error (prediction minus actual) at the largest checkpoint.
- Statistics, with family as the unit, n = 6, and again with ESM-2 excluded, n = 5:
  - For each baseline: the number of families where RMSE_law < RMSE_baseline, and an exact two-sided sign test (binomial, p = 0.5).
  - Mean over families of (RMSE_law - RMSE_baseline), with a family-level bootstrap CI (resample families with replacement, 10,000 times).
- The old assay-bootstrap pooled number (law - LL2 = -0.0885 [-0.1222, -0.0169], 2,000 resamples) is copied from `results/crossfam/task4_lofo_summary.csv` for continuity and labelled as such. It is not recomputed.

**Task C: next-scale-up (descriptive, no gate)**
- Shared (q, beta, s) = the same training-family fit as Task B. The held-out c0 is fit with A = 1 on all checkpoints except the largest, and the largest is predicted.
- FLAT = value at the 2nd-largest.
- LAST-STEP = line in log10 c through the last two points before the largest. For ProGen2, the M/Base point is their mean (same x), so the line runs through 764M (mean of M and Base) and L.
- Sign: actual = sign(y_largest - y_2nd-largest); predicted = sign(prediction - y_2nd-largest). FLAT predicts zero change, so its sign is counted as not correct.

**Task D: plateau test**
- Steps:
  - Every adjacent step as in cross-family Task 1. For ProGen2: S->M, S->Base, M->Base, M->L, Base->L, L->XL.
  - Named contrasts: ESM-2 650M->3B, 650M->15B, 3B->15B; ProGen2 Base->XL, M->XL.
- Difference = larger minus smaller, mean over assays, with a UniProt-clustered bootstrap CI.
- Classification, checked in this order: DECLINE if hi < 0; RISE if lo > 0; EQUIVALENT if -eps <= lo and hi <= eps; otherwise INDETERMINATE. A `within_eps` column also flags DECLINE/RISE rows whose CI lies inside +/-eps.

**Task E (EXPLORATORY)**
- ESM-2 only: d_i = 15B - 650M on 216 assays.
- Mean d_i per log10 Neff_L quartile (script 23 edges), with a clustered CI.
- OLS slope of d_i on z (standardized log10 Neff_L, ddof = 1), with a clustered CI.
- This contrast was chosen after seeing the argmax table, whose "best" was selected on the same data it is tested on.

**Gates (copied unchanged from the brief)**

GATE G5 (frozen): LAW has lower RMSE than EACH of LL2, FLAT and LLP in at least 5 of 6 families, AND the mean RMSE difference vs each baseline is negative. If LAW does not beat FLAT in at least 5 of 6, G5 FAILS, however it does against LL2.

GATE G6 (frozen): the claim "ESM-2 650M -> 15B is a plateau, not a decline" is supported only if that contrast is EQUIVALENT. If it comes back INDETERMINATE, say exactly that: the data cannot distinguish a plateau from a small decline. Do not soften it.

**Interpretation table (frozen; copied from the brief)**

- G5 pass: the forecast framing stays alive.
- G5 fail: forecasting is dead as a headline. Only the plateau analysis can carry a paper.
- G6 EQUIVALENT: plateau claim for ESM-2 is supported at margin eps.
- G6 INDETERMINATE: no plateau claim and no decline claim for ESM-2. The honest statement is that published peaks are within the resolution of the benchmark.

---

**G5 PASS.**
- LAW has lower RMSE than LL2 in 6/6 families, FLAT in 5/6 and LLP in 5/6.
- Mean RMSE difference vs LL2 is -0.0441 [-0.0975, -0.0119], vs FLAT -0.0395 [-0.0644, -0.0161], vs LLP -0.0317 [-0.0534, -0.0123] (family-level bootstrap).
- Sign tests are not significant at n = 6: p = 0.031 vs LL2, p = 0.219 vs FLAT and vs LLP.
- With ESM-2 excluded, LAW beats FLAT and LLP in only 4/5 families.

**G6 INDETERMINATE.** ESM-2 650M -> 15B = -0.0130 [-0.0298, +0.0036], eps = 0.0132. The data cannot distinguish a plateau from a small decline.

Per the frozen interpretation table:
- G5 pass: the forecast framing stays alive.
- G6 INDETERMINATE: no plateau claim and no decline claim for ESM-2. Published peaks are within the resolution of the benchmark.

**Reproducibility.** Two from-scratch runs gave identical md5 for all 6 CSVs. The fresh `lofo_one(MEAN, LC, 7)` matches the saved cross-family Task 4 predictions exactly (compared with round-trip float parsing).

## Task A: noise floor (217 assays, 186 proteins)

| Pair | Used for eps | Mean diff (second - first) [clustered CI] | SD across assays | max(\|lo\|, \|hi\|) |
|---|---|---|---|---|
| ProGen2 M -> Base | yes | -0.0030 [-0.0132, +0.0059] | 0.0706 | 0.0132 |
| ESM-1b -> ESM-1v (single) | no (info only: corpus differs) | -0.0228 [-0.0409, -0.0046] | 0.1226 | 0.0409 |

**eps = 0.0132, set by ProGen2 M vs Base**, the only accepted pair. If the rejected ESM-1b/1v pair were admitted, eps would be 0.0409.

**Weakness.** eps rests on a single replicate pair. M and Base also differ in context length (1024 vs 2048) and other recipe settings, so eps may under- or over-state pure seed noise. No seed-only replicate of any checkpoint exists in the table: the ESM-1v seeds appear only as one single model and an ensemble that contains it.

## Task B: leave-one-family-out forecast (217 assays)

Per-family RMSE over the predicted checkpoints, and signed error (prediction - actual) at the largest checkpoint.

| Held-out | n pred. | RMSE LAW | RMSE LL2 | RMSE FLAT | RMSE LLP | Err@largest LAW | LL2 | FLAT | LLP |
|---|---|---|---|---|---|---|---|---|---|
| ESM-2 | 4 | **0.0434** | 0.2171 | 0.1062 | 0.0813 | -0.0385 | +0.3563 | -0.1064 | +0.1448 |
| ProGen2 | 3 | 0.0094 | 0.0346 | **0.0081** | 0.0864 | -0.0146 | +0.0489 | -0.0137 | +0.1217 |
| ProGen3 | 4 | 0.0193 | 0.0477 | 0.0709 | **0.0147** | -0.0267 | +0.0833 | -0.0931 | +0.0214 |
| RITA | 2 | **0.0046** | 0.0279 | 0.0185 | 0.0472 | +0.0038 | +0.0349 | -0.0217 | +0.0571 |
| CARP | 2 | **0.0067** | 0.0187 | 0.0933 | 0.0307 | +0.0065 | +0.0027 | -0.1194 | +0.0433 |
| Tranception-noR | 1 | **0.0058** | 0.0077 | 0.0293 | 0.0193 | -0.0058 | +0.0077 | -0.0293 | +0.0193 |

| Comparison | LAW better | Exact sign test p (two-sided) | Mean RMSE_law - RMSE_baseline [family-bootstrap CI] |
|---|---|---|---|
| n = 6: vs LL2 | 6/6 | 0.031 | -0.0441 [-0.0975, -0.0119] |
| n = 6: vs FLAT | 5/6 | 0.219 | -0.0395 [-0.0644, -0.0161] |
| n = 6: vs LLP | 5/6 | 0.219 | -0.0317 [-0.0534, -0.0123] |
| n = 5, ESM-2 excluded: vs LL2 | 5/5 | 0.063 | -0.0182 [-0.0261, -0.0086] |
| n = 5, ESM-2 excluded: vs FLAT | 4/5 | 0.375 | -0.0349 [-0.0650, -0.0098] |
| n = 5, ESM-2 excluded: vs LLP | 4/5 | 0.375 | -0.0305 [-0.0564, -0.0084] |
| OLD assay-bootstrap pooled (cross-family Task 4, 2,000 resamples; continuity only): vs LL2 | | | -0.0885 [-0.1222, -0.0169] |

- LLP slope (mean of training families' 2-smallest slopes) ranges from 0.103 to 0.125 per log10 c across folds.
- In the ProGen2 fold, FLAT predicts Base at M's own size (Base is a replicate of M), which favours FLAT there.
- Leakage check: each fold's shared fit excludes the held-out family. LAW, LL2, FLAT and LLP use only the held-out family's 2 smallest checkpoints. LLP's slope uses only the training families.
- The family-bootstrap CIs treat the 6 folds as independent, but their training sets overlap (each pair of folds shares 4 families). With n = 6 these CIs are rough.

## Task D: plateau test (217 assays; eps = 0.0132)

| Family | Step (larger - smaller) | Mean diff [clustered CI] | Class |
|---|---|---|---|
| ESM-2 | 8M->35M / 35M->150M / 150M->650M | +0.1132 [+0.0916, +0.1375] / +0.0817 [+0.0606, +0.1052] / +0.0377 [+0.0250, +0.0513] | RISE / RISE / RISE |
| ESM-2 | 650M->3B | -0.0061 [-0.0176, +0.0055] | INDETERMINATE |
| ESM-2 | 3B->15B | -0.0069 [-0.0170, +0.0030] | INDETERMINATE |
| **ESM-2 (named, G6)** | **650M->15B** | **-0.0130 [-0.0298, +0.0036]** | **INDETERMINATE** |
| ProGen2 | S->M / S->Base | +0.0477 [+0.0344, +0.0617] / +0.0447 [+0.0285, +0.0607] | RISE / RISE |
| ProGen2 | M->Base | -0.0030 [-0.0132, +0.0059] | EQUIVALENT (this is the eps pair itself) |
| ProGen2 | M->L | +0.0004 [-0.0082, +0.0098] | EQUIVALENT |
| ProGen2 | Base->L | +0.0034 [-0.0073, +0.0150] | INDETERMINATE |
| ProGen2 | L->XL | +0.0133 [-0.0037, +0.0314] | INDETERMINATE |
| ProGen2 (named) | Base->XL / M->XL | +0.0167 [-0.0034, +0.0386] / +0.0137 [-0.0045, +0.0329] | INDETERMINATE / INDETERMINATE |
| ProGen3 | 112m->219m / ->339m / ->762m / ->1B | +0.0453 / +0.0310 / +0.0264 / +0.0274 (all CIs > 0) | RISE x4 |
| ProGen3 | 1B->3B | +0.0083 [-0.0000, +0.0165] | INDETERMINATE |
| RITA | S->M / M->L | +0.0518 [+0.0374, +0.0663] / +0.0145 [+0.0045, +0.0249] | RISE / RISE |
| RITA | L->XL | +0.0072 [-0.0013, +0.0164] | INDETERMINATE |
| CARP | 600K->38M / 38M->76M / 76M->640M | +0.1785 / +0.0562 / +0.0632 (all CIs > 0) | RISE x3 |
| Tranception-noR | S->M / M->L | +0.0551 [+0.0410, +0.0695] / +0.0293 [+0.0139, +0.0461] | RISE / RISE |

- No step or contrast is a DECLINE.
- Every ESM-2 step at or above 650M, and the ProGen2 764M -> XL contrasts, are INDETERMINATE: their CIs are wider than +/-eps and include 0.
- Full CIs for every row are in `plateau_steps.csv`.

## Task C: next-scale-up forecast (descriptive; 217 assays)

| Family (largest) | Fit points | Actual | Actual final step | LAW pred (err) | FLAT pred (err) | LAST-STEP pred (err) | Sign correct LAW / FLAT / LAST |
|---|---|---|---|---|---|---|---|
| ESM-2 (15B) | 5 | 0.4253 | -0.0069 | 0.3868 (-0.0385) | 0.4321 (+0.0069) | 0.4252 (-0.0001) | yes / no / yes |
| ProGen2 (XL) | 4 | 0.4056 | +0.0133 | 0.3911 (-0.0145) | 0.3923 (-0.0133) | 0.3938 (-0.0118) | no / no / yes |
| ProGen3 (3B) | 5 | 0.4106 | +0.0083 | 0.3842 (-0.0264) | 0.4023 (-0.0083) | 0.4400 (+0.0294) | no / no / yes |
| RITA (XL) | 3 | 0.3837 | +0.0072 | 0.3873 (+0.0037) | 0.3765 (-0.0072) | 0.3868 (+0.0032) | yes / no / yes |
| CARP (640M) | 3 | 0.3895 | +0.0632 | 0.3956 (+0.0061) | 0.3263 (-0.0632) | 0.4997 (+0.1102) | yes / no / yes |
| Tranception-noR (L) | 2 | 0.3853 | +0.0293 | 0.3795 (-0.0058) | 0.3560 (-0.0293) | 0.3930 (+0.0077) | yes / no / yes |

Sign correct: LAW 4/6, FLAT 0/6 (by rule), LAST-STEP 6/6. Mean |error|: LAW 0.0158, FLAT 0.0213, LAST-STEP 0.0271.

## Task E (EXPLORATORY): ESM-2 15B - 650M by depth (216 assays, script 23 edges)

**This contrast was chosen after seeing the argmax table, whose "best" checkpoint was selected on the same data it is tested on.**

| Quartile of log10 Neff_L | n assays / proteins | Mean d = 15B - 650M [clustered CI] |
|---|---|---|
| Q1 (shallowest) | 55 / 48 | +0.0335 [+0.0015, +0.0684] |
| Q2 | 53 / 41 | -0.0129 [-0.0440, +0.0214] |
| Q3 | 55 / 51 | -0.0243 [-0.0453, -0.0033] |
| Q4 (deepest) | 53 / 47 | -0.0504 [-0.0882, -0.0159] |
| OLS slope of d on z (per 1 SD log10 Neff_L) | 216 / 186 | -0.0241 [-0.0403, -0.0089] |

## Deviations

1. **Law not rewritten.** The law, fit and LOFO functions were imported from `scripts/21_crossfam.py` via importlib, so nothing was copied. Script 22 saves no fits. The comparison was made against script 21's saved Task 4 predictions instead, and they matched exactly.
2. **Task E uses 216 assays**, not 217, because log10 Neff_L is undefined for SPG1_STRSG_Olson_2014.
3. **Old pooled number.** The assay-bootstrap pooled value is copied from the 2,000-resample cross-family run, not recomputed with 10,000 resamples.
4. **Two float-parsing fixes**, made before results were reported. First, the saved-vs-rerun LOFO check initially failed because pandas' default CSV float parser is one ulp off; it now uses round-trip parsing (the values were identical). Second, Task E first read script 23's quartile edges with the same parser. Two assays tied exactly at the q25 edge then fell into Q2 (n = 53/55 instead of 55/53). With round-trip parsing the quartile membership matches script 23 exactly.
5. **ProGen2 M/Base handling.** In Task B, Base is "predicted" at M's size because the 2 smallest checkpoints are S and M (as in cross-family Task 4). In Task C, the LAST-STEP line uses the mean of M and Base at 764M.

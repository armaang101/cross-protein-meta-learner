# IMLO v3: protect and explain the cross-protein result

Script: `scripts/29_crossprot_v3.py` (stages `study`, `ladder`, `report`; imports `28_crossprot_stack.py` read-only).
Tables: `results/crossprot_v3/item1..item5_*.csv`. No new modelling beyond the v2 methods (A1, A2, A3, B0).

All numbers are mean per-assay Spearman over the 216 assays, unless stated otherwise. Brackets give 95% bootstrap CIs (B = 2000, seed 0), clustered by UniProt unless stated otherwise. B0 is the single model with the best mean Spearman on the training assays.

## Bottom line

- The cross-protein gain survives holding out whole studies. A3 − B0 is +0.082 [+0.073, +0.093] under study-held-out CV, against +0.092 in v2.
- What does not survive is most of A3's edge over the linear blend: A3 − A1 falls from +0.028 [+0.021, +0.034] (v2) to +0.007 [+0.003, +0.011] (study CV).
  - In v2, that edge came from the Tsuboyama assays learning from other Tsuboyama assays. On those 64 assays A3 − A1 was +0.069 in v2 and +0.000 under study CV.
  - On the other 152 assays the edge is about +0.010 in both setups.

## Item 1: study-held-out CV

How the folds were built:
- Study = author + year parsed from DMS_id, so all of Tsuboyama_2023 is one study.
- To keep both rules (no study and no UniProt on both sides), groups are connected components of study ∪ UniProt. That gives 107 groups.
- 5 outer folds, balanced by assay count: 64 / 38 / 38 / 38 / 38. Tsuboyama (64 assays, sharing no protein with other studies) fills fold 0 on its own.
- Inner CV (3 folds) is grouped the same way. Seeds [0, 29, f].

| split | test assays | B0 | A1 − B0 | A2 − B0 | A3 − B0 |
|---|---|---|---|---|---|
| v2 UniProt 5-fold (reference) | 216 | 0.5349 | +0.0640 [+0.0549, +0.0732] | +0.0788 [+0.0687, +0.0890] | +0.0917 [+0.0806, +0.1033] |
| study-held-out 5-fold | 216 | 0.5131 | +0.0751 [+0.0653, +0.0850] | +0.0780 [+0.0676, +0.0885] | +0.0824 [+0.0727, +0.0925] |
| same, CI clustered by study group | 216 | | [+0.0589, +0.0857] | [+0.0631, +0.0877] | [+0.0683, +0.0917] |
| per type: Activity | 43 | | +0.0663 | +0.0708 | +0.0716 |
| per type: Binding | 12 | | +0.0490 | +0.0276 (CI crosses 0) | +0.0475 |
| per type: Expression | 18 | | +0.0495 | +0.0506 | +0.0552 |
| per type: OrganismalFitness | 77 | | +0.0732 | +0.0855 | +0.0905 |
| per type: Stability | 66 | | +0.0949 | +0.0904 | +0.0938 |
| train without Tsuboyama → its 64 assays (B0 = S3F_MSA) | 64 | 0.5853 | +0.0932 [+0.0784, +0.1096] | +0.0897 [+0.0749, +0.1065] | +0.0932 [+0.0770, +0.1101] |
| train only on Tsuboyama → other 152 (B0 = ProSST-2048) | 152 | 0.4628 | +0.0165 [+0.0012, +0.0318] | +0.0227 [+0.0078, +0.0379] | **−0.0149 [−0.0311, +0.0020]** |

- Absolute means under study CV: A1 0.5882, A2 0.5911, A3 0.5956. In v2 they were 0.5989, 0.6136 and 0.6266.
- Per-type CIs for the study-CV rows are in `item1_study_heldout.csv`. Every type's lower bound is above 0 except A2 on Binding.
- Under study clustering, the Stability CIs are very wide (for A2, −0.03 to +0.26). Almost all Stability assays come from one study, so there are effectively about 3 clusters.

**Summary: the blend's gain over B0 survives holding out studies (+0.075 to +0.082, all types positive). A3's extra gain over a linear blend was mostly within-study (Tsuboyama) learning. A blend trained on Tsuboyama alone barely helps elsewhere, and A3 trained there hurts (−0.015).**

## Item 2: official ProteinGym aggregation

Aggregation steps:
1. Average repeated assays within each protein.
2. Average proteins within each coarse type.
3. Weight the 5 types equally.

The bootstrap resamples UniProt clusters through the same nesting.

| folds | method | plain mean | official aggregate | plain − B0 | official − B0 |
|---|---|---|---|---|---|
| v2 UniProt | B0 | 0.5349 | 0.5141 [0.4880, 0.5378] | | |
| v2 UniProt | A1 | 0.5989 | 0.5730 [0.5439, 0.5998] | +0.0640 | +0.0589 [+0.0480, +0.0693] |
| v2 UniProt | A2 | 0.6136 | 0.5808 [0.5512, 0.6080] | +0.0788 | +0.0667 [+0.0559, +0.0764] |
| v2 UniProt | A3 | 0.6266 | 0.5915 [0.5642, 0.6173] | +0.0917 | +0.0774 [+0.0667, +0.0888] |
| study-held-out | B0 | 0.5131 | 0.4999 [0.4747, 0.5238] | | |
| study-held-out | A1 | 0.5882 | 0.5669 [0.5381, 0.5933] | +0.0751 | +0.0670 [+0.0560, +0.0773] |
| study-held-out | A2 | 0.5911 | 0.5654 [0.5368, 0.5919] | +0.0780 | +0.0655 [+0.0552, +0.0752] |
| study-held-out | A3 | 0.5956 | 0.5722 [0.5433, 0.5993] | +0.0824 | +0.0723 [+0.0603, +0.0851] |

**Summary: the official aggregation shrinks every gain by about 0.01, because it down-weights the 64 Stability assays. It leaves the ranking and the sign unchanged: official A3 − B0 is +0.077 (v2) and +0.072 (study CV).**

## Item 3: information ladder

Setup:
- Folds are the v2 UniProt folds, with the same inner folds as v2.
- A2 is re-tuned by inner CV at each rung.
- A3 uses the v2 fold-chosen hyperparameters at every rung. Rung e for A3 is the v2 A3 result itself.
- Each model's family is in `item3_ladder_models.csv`.

| rung | models | families added (models) | A2 | A2 − B0 | A3 | A3 − B0 |
|---|---|---|---|---|---|---|
| a. ESM-2, six sizes | 6 | ESM-2 (6) | 0.4688 | −0.0660 [−0.0893, −0.0451] | 0.5303 | −0.0046 [−0.0201, +0.0111] |
| b. all sequence-only PLMs | 45 | CARP 4, ESM-1 3, ESM3/ESM-C 3, ProGen2 5, ProGen3 6, ProtGPT2 1, RITA 4, UniRep 2, VESPA 3, Wavenet 1, xTrimoPGLM 7 | 0.5465 | +0.0116 [−0.0028, +0.0250] | 0.5754 | +0.0406 [+0.0256, +0.0548] |
| c. b + MSA-based | 65 | MSA alignment-based 8, MSA Transformer 2, PoET 1, Tranception/TranceptEVE 9 | 0.5576 | +0.0228 [+0.0079, +0.0365] | 0.5856 | +0.0508 [+0.0360, +0.0653] |
| d. c + structure-aware / inverse folding | 91 | ProSST 6, SaProt 2, ProtSSN 10, S2F/S3F 4, ESM-IF1 1, VenusREM 1, ESCOTT 1, RSALOR 1 | 0.6123 | +0.0775 [+0.0677, +0.0877] | 0.6249 | +0.0901 [+0.0792, +0.1009] |
| e. all 95 | 95 | ProteinMPNN, MIF, MIFST, MULAN_small | 0.6136 | +0.0788 [+0.0687, +0.0890] | 0.6266 | +0.0917 [+0.0806, +0.1033] |

B0 is the best single model among all 95 (VenusREM in v2), so the lower rungs are compared against a model they do not contain.

**Summary: structure-aware and inverse-folding models are where the gain comes from. Adding them takes A2 from +0.023 to +0.078. Sequence-only PLMs alone roughly tie B0 when blended linearly. ESM-2 sizes alone lose to B0 under A2 and tie it under A3.**

## Item 4: A3 ablations

Setup:
- v2 UniProt folds, with the v2 fold-chosen hyperparameters (not re-tuned).
- "Scores" means z plus rho_hat: per-model z-scores and each model's predicted per-assay Spearman.
- "Meta" means coarse type, taxon, log Neff/L and log length.
- "Variant" means wt aa, mut aa, BLOSUM62, relative position and number of mutations.

| features | n | mean | − B0 | − full A3 |
|---|---|---|---|---|
| scores only (z + rho_hat) | 190 | 0.6120 | +0.0771 [+0.0676, +0.0876] | −0.0146 [−0.0194, −0.0101] |
| scores + meta | 194 | 0.6160 | +0.0812 [+0.0716, +0.0914] | −0.0105 [−0.0147, −0.0065] |
| scores + variant | 195 | 0.6217 | +0.0869 [+0.0765, +0.0978] | −0.0048 [−0.0074, −0.0025] |
| variant + meta only (no model scores) | 9 | 0.3595 | −0.1753 [−0.1932, −0.1565] | −0.2670 [−0.2821, −0.2516] |
| full A3 (v2) | 199 | 0.6266 | +0.0917 [+0.0806, +0.1033] | |

**Summary: almost all of A3 is the model scores. Scores alone give +0.077, about the same as the linear A2. Variant features add about 0.010, meta about 0.005, and both together about 0.015. Without the scores, the features score 0.36.**

## Item 5: A1 weights and negative weights

Columns:
- rho_i: the model's mean per-assay Spearman.
- corr_VenusREM: the mean per-assay Pearson correlation between the model's z-scores and VenusREM's.
- Weight: the A1 weight, normalized per fold to sum |w| = 1, then averaged over the 5 v2 folds.

All 95 models are in `item5_A1_weights.csv`. **37 of 95 models have a negative mean weight; 27 are negative in all 5 folds.**

| model | family | rho_i | corr_VenusREM | weight | negative in all folds |
|---|---|---|---|---|---|
| CARP_600K | CARP | 0.093 | 0.264 | −0.0346 | yes |
| ESM2_8M | ESM-2 | 0.205 | 0.461 | −0.0276 | yes |
| Site_Independent | MSA alignment-based | 0.369 | 0.574 | −0.0187 | yes |
| xTrimoPGLM-1B-MLM | xTrimoPGLM | 0.398 | 0.641 | −0.0183 | yes |
| SaProt_35M_AF2 | SaProt | 0.413 | 0.735 | −0.0163 | yes |
| Progen2_medium | ProGen2 | 0.393 | 0.599 | −0.0144 | yes |
| ESM1v_single | ESM-1 | 0.397 | 0.640 | −0.0136 | yes |
| ProtSSN_k10_h1280 | ProtSSN | 0.455 | 0.710 | −0.0119 | yes |
| VESPAl | VESPA | 0.423 | 0.647 | −0.0102 | yes |
| Wavenet | Wavenet | 0.390 | 0.590 | −0.0099 | yes |
| Unirep_evotune | UniRep | 0.355 | 0.526 | −0.0095 | yes |
| ESM1b | ESM-1 | 0.420 | 0.663 | −0.0093 | yes |
| Unirep | UniRep | 0.178 | 0.371 | −0.0086 | yes |
| Progen2_large | ProGen2 | 0.393 | 0.593 | −0.0073 | yes |
| RITA_s | RITA | 0.310 | 0.521 | −0.0069 | yes |
| SiteRM | MSA alignment-based | 0.441 | 0.685 | −0.0063 | no |
| ProtSSN_k20_h1280 | ProtSSN | 0.466 | 0.720 | −0.0061 | yes |
| Progen3_112m | ProGen3 | 0.273 | 0.455 | −0.0056 | yes |
| xTrimoPGLM-7B-CLM | xTrimoPGLM | 0.088 | 0.071 | −0.0053 | yes |
| Tranception_L_no_retrieval | Tranception/TranceptEVE | 0.386 | 0.580 | −0.0051 | no |
| ESM2_35M | ESM-2 | 0.319 | 0.600 | −0.0047 | yes |
| MSA_Transformer_single | MSA Transformer | 0.440 | 0.661 | −0.0046 | yes |
| ProtSSN_k10_h768 | ProtSSN | 0.448 | 0.690 | −0.0046 | yes |
| Progen2_xlarge | ProGen2 | 0.406 | 0.598 | −0.0045 | yes |
| Tranception_M | Tranception/TranceptEVE | 0.442 | 0.687 | −0.0043 | yes |
| ESM2_150M | ESM-2 | 0.401 | 0.691 | −0.0038 | no |
| S2F | S2F/S3F | 0.475 | 0.727 | −0.0036 | no |
| MULAN_small | MULAN | 0.304 | 0.523 | −0.0034 | no |
| Tranception_S_no_retrieval | Tranception/TranceptEVE | 0.301 | 0.517 | −0.0033 | no |
| Tranception_S | Tranception/TranceptEVE | 0.430 | 0.681 | −0.0032 | no |
| ESMC-600M | ESM3/ESM-C | 0.435 | 0.677 | −0.0031 | no |
| xTrimoPGLM-100B-int4 | xTrimoPGLM | 0.385 | 0.552 | −0.0023 | yes |
| ProtSSN_k20_h768 | ProtSSN | 0.465 | 0.721 | −0.0022 | yes |
| ProtSSN_ensemble | ProtSSN | 0.473 | 0.732 | −0.0021 | yes |
| ProtSSN_k30_h512 | ProtSSN | 0.462 | 0.717 | −0.0019 | yes |
| TranceptEVE_L | Tranception/TranceptEVE | 0.475 | 0.699 | −0.0010 | no |
| Progen2_base | ProGen2 | 0.390 | 0.583 | −0.0007 | no |

Correlations across the 95 models:
- Weight vs rho_i: Pearson 0.49.
- Weight vs corr_VenusREM: Pearson 0.42.
- rho_i vs corr_VenusREM: Pearson 0.92.

Mean rho_i is 0.376 for negative-weight models and 0.427 for positive-weight models.

**Summary: negative weights go to weaker models and to members of families that already have a stronger sibling in the blend (ProtSSN, ProGen2, ESM-1/ESM-2, xTrimoPGLM). The blend uses them as contrasts: it subtracts the generic part of the signal the zoo shares. They are not scored as signs of anti-fitness. Read individual weights with care: in this 95-way collinear ridge, 10 of the 37 negative weights change sign across folds.**

## Deviations and notes

- **Study groups.** Study-held-out folds use study ∪ UniProt components (107 groups), not bare studies, so that no protein spans a split either.
- **Tsuboyama splits.**
  - Tsuboyama is a single component that fills study fold 0, so "train without Tsuboyama" is exactly study fold 0, reused rather than refit.
  - "Train only on Tsuboyama" has a single study, so its inner CV groups by UniProt.
- **A3 in item 1 was re-tuned per fold** with the reduced v2 grid: 2 configs × 4 stages, 3 inner folds.
- **Items 3 and 4.** The A3 rungs and ablations reuse the v2 fold-chosen A3 hyperparameters; nothing was re-tuned per feature set.
- **ESM3/ESM-C** counts as sequence-only, following the project family map.
- **Rung e** adds 4 models beyond the user's (d) list: ProteinMPNN, MIF, MIFST and MULAN_small.
- **Sanity checks.**
  - The A2 rung-e result reproduces v2 A2 per assay (|diff| < 1e-6).
  - The official-aggregation point estimates match a direct groupby computation.
- **A3 − A1 / A2 gaps** (from `_study_per_assay.csv` vs v2, UniProt-clustered):

  | comparison | study CV | v2 |
  |---|---|---|
  | A3 − A1 | +0.0073 [+0.0032, +0.0111] | +0.0277 [+0.0212, +0.0343] |
  | A3 − A2 | +0.0045 [+0.0011, +0.0081] | +0.0129 [+0.0086, +0.0175] |
  | A2 − A1 | +0.0028 [−0.0013, +0.0067] | +0.0147 [+0.0103, +0.0193] |

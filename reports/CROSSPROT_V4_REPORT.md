# IMLO v4: ladder confound and full-matrix weights (ridge only)

Script: `scripts/30_crossprot_v4.py` (imports `29_crossprot_v3.py` and `28_crossprot_stack.py` read-only).
Tables: `results/crossprot_v4/`. No new headline modelling.

Setup:
- Folds are the v2 UniProt 5-fold split, with the same inner folds (seed [0, 28, f]).
- Each number is the mean per-assay Spearman over the 216 assays.
- Brackets give 95% bootstrap CIs (B = 2000, seed 0), clustered by UniProt.
- B0 is VenusREM. It is the training-best model in every fold, and its held-out mean is 0.5349.

## Bottom line

- **The jump at the structure-aware rung is not just VenusREM arriving.**
  - Adding VenusREM alone to rung c recovers about half of the c → d jump (+0.027 of +0.055).
  - Rung d without VenusREM gets the whole jump: A2 − B0 is +0.0775, the same as d with VenusREM.
  - Once the other structure-aware and inverse-folding models are in, VenusREM adds nothing (d − (d minus VenusREM) = −0.0000 [−0.0002, +0.0002]).
- **Theory weights w = (C + λI)⁻¹ρ reproduce A1 broadly but not exactly.**
  - Per fold, the rank correlation with the A1 weights is 0.73–0.79 and sign agreement is 77–88%.
  - Held out, the theory blend scores 0.5884. That is +0.054 over B0 but −0.010 [−0.014, −0.007] below A1.

## Item 1: ladder confound

Item 1 uses the A2 ridge, re-tuned by inner CV at each rung, the same way as in v3 item 3. Rung c reproduces v3 exactly (max |diff| = 0). The rows marked v3 are reused from v3 and v2.

| rung | models | A2 | A2 − B0 |
|---|---|---|---|
| c (as before) | 65 | 0.5576 | +0.0228 [+0.0079, +0.0365] |
| c + VenusREM only | 66 | 0.5842 | +0.0493 [+0.0401, +0.0586] |
| d (v3) | 91 | 0.6123 | +0.0775 [+0.0677, +0.0877] |
| d minus VenusREM | 90 | 0.6124 | +0.0775 [+0.0676, +0.0878] |
| e (v3, = v2 A2) | 95 | 0.6136 | +0.0788 [+0.0687, +0.0890] |
| e minus VenusREM | 94 | 0.6135 | +0.0786 [+0.0684, +0.0889] |

Paired contrasts:

| contrast | difference |
|---|---|
| (c + VenusREM) − c | +0.0266 [+0.0204, +0.0334] |
| (d minus VenusREM) − c | +0.0547 [+0.0456, +0.0642] |
| d − (c + VenusREM) | +0.0281 [+0.0228, +0.0336] |
| d − (d minus VenusREM) | −0.0000 [−0.0002, +0.0002] |
| e − (e minus VenusREM) | +0.0002 [−0.0002, +0.0005] |

**Summary: VenusREM on its own is worth about +0.027 over rung c. The other structure-aware and inverse-folding models (ProSST, SaProt, ProtSSN, S2F/S3F, ESM-IF1, ESCOTT, RSALOR) carry the full jump without it. Without VenusREM, the 90- and 94-model blends still beat VenusREM by +0.078 to +0.079, so the headline gain is not VenusREM scoring against itself.**

## Item 2: full-matrix theory weights

How w_theory was computed, per outer fold, on training assays only:
- C is the mean over training assays of the 95 × 95 per-assay Pearson correlation of the z-scores, computed on all rows.
- ρ is each model's mean Spearman over the training assays.
- w_theory = (C + λI)⁻¹ρ.
- λ comes from an 11-value grid, 10⁻³ to 10² in half-decade steps. It was chosen by the mean inner-CV Spearman over the training assays, using the same 3 inner folds as A1. C and ρ were recomputed on each inner-training split, and the test folds were never scored during selection.

λ = 0.316 was chosen in all 5 folds. It is inside the grid: the inner score is 0.571 at 10⁻³, peaks at 0.588 at λ = 0.316 and falls to 0.534 at 10².

| fold | λ | inner CV | Spearman(w_theory, w_A1) | Pearson | sign agreement | negatives (theory / A1) |
|---|---|---|---|---|---|---|
| 0 | 0.316 | 0.5828 | 0.764 | 0.794 | 0.863 | 37 / 42 |
| 1 | 0.316 | 0.5849 | 0.758 | 0.780 | 0.832 | 36 / 42 |
| 2 | 0.316 | 0.5916 | 0.728 | 0.751 | 0.768 | 35 / 37 |
| 3 | 0.316 | 0.5903 | 0.779 | 0.785 | 0.863 | 35 / 40 |
| 4 | 0.316 | 0.5894 | 0.787 | 0.787 | 0.884 | 37 / 38 |
| fold-mean weights | | | 0.768 | | 0.853 | |

Held-out results (v2 UniProt folds):

| method | mean | − B0 | − A1 |
|---|---|---|---|
| B0 (VenusREM) | 0.5349 [0.5137, 0.5577] | | |
| A1 | 0.5989 [0.5767, 0.6212] | +0.0640 [+0.0549, +0.0732] | |
| w_theory | 0.5884 [0.5662, 0.6104] | +0.0536 [+0.0440, +0.0636] | −0.0104 [−0.0136, −0.0074] |

w_theory beats B0 on 81% of assays and A1 on 27%.

Which weights agree:
- **Negative weights.** 27 models are negative in all 5 folds under A1, and 28 under w_theory. 21 are in both lists.
- **Negative under A1 only:** Site_Independent, Unirep_evotune, ESM1b, Progen3_112m, xTrimoPGLM-7B-CLM, Progen2_xlarge.
- **Negative under w_theory only:** SiteRM, ESM2_150M, MULAN_small, Tranception_S_no_retrieval, TranceptEVE_L, CARP_38M, CARP_76M.
- **Largest positive weights.** Both put them on the ProSST family, VenusREM, RSALOR and ESCOTT.
- **Biggest single disagreement:** VespaG, with a weight of 0.084 under w_theory against 0.026 under A1 (normalized to Σ|w| = 1, fold mean).

A1's own penalty, rescaled to the per-assay scale (λ_A1 / n_train = 0.06–0.18), does not bring the two closer. At that λ, w_theory has a rank correlation of 0.67–0.76 with A1, versus 0.73–0.79 at the chosen λ. The match at the chosen λ is shown for all grid values in `item2_lambda_grid_train_only.csv`; that file uses no test data.

**Summary: the population-moment solution (C + λI)⁻¹ρ captures most of A1's structure:**
- the same heavy positive weights on the structure-aware models;
- about three quarters of the all-fold negative weights;
- rank correlation of about 0.77.

**It also recovers 84% of A1's gain over B0 (+0.054 of +0.064). The remaining 0.010 is significant, so A1 is not just the theory formula. This run did not test where the difference comes from. A1 differs in three ways:**
- its target is the per-assay blom-transformed y, not Spearman ρ;
- it is fit on capped rows;
- it fits an intercept.

## Notes

- **Correlation rows.** C uses all rows of each assay; A1's Gram uses the ≤ 5,000 capped rows.
- **Held-out rows.** The theory blend is scored on all rows of each test assay, like A1 and B0.
- **A1 weights** are the cached v2 fold refits (`w_A1_f{f}.npy`).

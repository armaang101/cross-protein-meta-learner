# IMLO cross-protein stack report (v2): learn the blend across proteins

## Summary

1. **Winner, with zero target labels:** A3 (HistGradientBoosting, chosen as HEADLINE on inner CV before any test fold was scored) scores **0.6266 [0.6026, 0.6502]**, against 0.5349 for B0 (VenusREM).
2. **A3 − B0 = +0.0917 [+0.0806, +0.1033]**; **A3 − B0t = +0.0934 [+0.0822, +0.1054]**. This is far above +0.01. A3 beats B0 on 199 of 216 assays and in all 5 folds (+0.075 to +0.105).
3. Learned linear blends get most of the gain. A1 global ridge reaches 0.5989 (+0.064 over B0); A2 hierarchical ridge reaches 0.6136 (+0.079). A3 − A2 = +0.013 [+0.009, +0.018].
4. Choosing a model per selection type does nothing: B0t − B0 = −0.002 [−0.015, +0.010]. Learning a blend works where choosing one model does not.
5. The gain holds in every selection type, from +0.046 (Binding) to +0.122 (Stability). Without the 66 Stability assays it is still +0.079 [+0.065, +0.091].
6. Dropping 13 proteins that have a near-identical homolog in another fold (sequence overlap allowed under the UniProt rule) leaves the gain unchanged: +0.092 [+0.081, +0.104].
7. **Zoo size vs parameters:** ESM-2 peaks at 650M (0.439), and 3B and 15B are no better. A3 on the 5 models picked by the ridge's greedy order already reaches 0.612; on 20 it reaches 0.627, equal to all 95. An equal-weight average of the same subsets stays at 0.52–0.57. For the greedy subsets it peaks at 3 models and then declines.
8. **Labels on top:** A3 already beats B0 at k = 0, so the smallest k with CI > 0 against B0 is **k = 0**. That holds for both split types and both variants.
9. On the same held-out variants, the target's own labels add little to the A3 score. Under random splits they add +0.012 at k = 24, +0.026 at k = 48 and +0.043 at k = 96 (all CIs above 0). Under position-blocked splits they add only +0.005 at k = 48 and +0.009 at k = 96. With an OLS scale (H2), k ≤ 16 is worse than A3 alone.
10. A label-only ridge (B2) needs about 96 labels to match A3 with zero labels under random splits (0.6525), and it never matches it under blocked splits (0.5992 at k = 96).

## Setup

- **Script:** `scripts/28_crossprot_stack.py`, run in five stages: `prep`, `inner`, `test`, `fewshot`, `report`, plus `t2a3` for Task 2.
  - Run it with `py -3.13 -P scripts/28_crossprot_stack.py <proteingym_dir> <stage> [workers]`.
  - The per-assay cache goes in `$CROSSPROT_CACHE` (default `results/crossprot/_cache`); `prep` rebuilds it.
- **Shared code**, imported read-only via importlib:
  - script 13: `read_assay` with `mutant`, `zscore`, `spectral`, `FAMILIES`;
  - script 25: `blom`, `spearman_cols`, `dual_ridge`, `LAMS`, `MUT`;
  - script 26: `blocks`, `blocked_draws`, `draws`.
  - The per-assay `rho_hat` comes from `results/labelfree/per_assay_rho_hat.csv`.
- **Step 0 (asked first): no cross-protein stack over the 95 models existed.**
  - Script 12 learns blend weights on training folds, but only for 2–3 ESM-2/ProGen2 models.
  - Scripts 25 and 26 fit within each assay, using that assay's own labels.
  - Script 13 uses no labels.
- **Hard rule, and a fold re-split:** the v2 folds break the rule. **21 UniProt IDs (49 assays) appear in more than one fold.**
  - New folds were built grouped by UniProt: 5 folds of 44/43/43/43/43 assays and 38/37/37/37/37 proteins, balanced by assay count, seed 0. They are in `results/crossprot/folds_and_meta.csv`.
  - Every outer and inner split uses these UniProt groups, including:
    - the inner CV for hyperparameters (3 UniProt-grouped inner folds within each training set, asserted);
    - the greedy orders;
    - the λ choices in Task 3.
- **Sanity checks** (`sanity.csv`, asserted):
  - On the new folds, B0 is VenusREM in all 5 folds, at **0.5349**.
  - The plain average is **0.5220** and spectral weights are **0.5267**, both matching script 13.
  - Cached per-model Spearman equals script 13's CSV exactly (max difference 0.0).
  - Task 3 draws reproduce script 25 (B0 at k = 48 on a test assay: 0.4376 = 0.4376).
  - Task 3's B2 at k = 48 on random splits is 0.6237, matching script 26.
- **Data:**
  - Features: the 95 per-assay z-scores.
  - Target: DMS_score as Blom scores, computed within each assay on all its variants.
  - Training rows: a random 5,000 per assay (seed [0, 28, i]), or all variants if fewer — 611,844 rows in total.
  - Sample weights are 1/n_cap, so **each assay carries equal total weight**. The cap alone would not do that, because small assays have fewer than 5,000 rows.
  - Evaluation: all variants of every held-out assay.
- **Metric:** Spearman per assay, averaged over held-out assays. CIs come from a UniProt-clustered bootstrap, 2,000 resamples, seed 0.

## Task 1: zero target labels

`task1_heldout.csv`, `plots/crossprot/task1_heldout.png`

| method | mean ρ [95% CI] | − B0 | − B0t | inner-CV score |
|---|---|---|---|---|
| B0 best single model (VenusREM in all folds) | 0.5349 [0.5137, 0.5577] | | +0.0017 [−0.0103, +0.0145] | |
| B0t best single model per coarse_selection_type | 0.5332 [0.5096, 0.5574] | −0.0017 [−0.0145, +0.0103] | | |
| B5 equal-weight top-5 (training-fold Spearman) | 0.5725 [0.5513, 0.5943] | +0.0376 [+0.0306, +0.0449] | +0.0393 [+0.0294, +0.0495] | |
| AVG plain average, 95 models | 0.5220 [0.5001, 0.5440] | −0.0129 [−0.0267, +0.0000] | −0.0112 [−0.0227, −0.0009] | |
| spectral weights (label-free) | 0.5267 [0.5044, 0.5483] | −0.0082 [−0.0222, +0.0051] | −0.0065 [−0.0183, +0.0038] | |
| A1 global ridge | 0.5989 [0.5767, 0.6212] | +0.0640 [+0.0549, +0.0732] | +0.0657 [+0.0551, +0.0766] | 0.5985 |
| A2 hierarchical ridge | 0.6136 [0.5909, 0.6359] | +0.0788 [+0.0687, +0.0890] | +0.0804 [+0.0703, +0.0907] | 0.6125 |
| **A3 HistGradientBoosting (HEADLINE)** | **0.6266 [0.6026, 0.6502]** | **+0.0917 [+0.0806, +0.1033]** | **+0.0934 [+0.0822, +0.1054]** | **0.6247** |

**Headline choice** (`task1_inner_cv.csv`, `task1_headline_choice.csv`): A3 had the best inner-CV score in all 5 outer folds. The choice was written to disk before the `test` stage ran.

**Method details**
- **A1:** ridge on [1, z], with λ from {10^−2 … 10^5}. The chosen λ is 10–32.
- **A2:** ridge on three blocks:
  - [1, z, z·ρ̂] with penalty λ_g;
  - a per-type shift on z, with its own penalty λ_t ∈ {1, 10, …, 10^4, ∞}.

  It chose λ_g = 10–32 and **λ_t = 10 in every fold, the smallest value in the grid.**
- **A3:** 199 features:
  - 95 z-scores and 95 ρ̂;
  - coarse selection type and taxon (categorical);
  - log10 MSA_Neff_L and log10 length;
  - wild-type aa and mutant aa (categorical);
  - BLOSUM62, relative position and number of mutations.

  The grid was max_leaf_nodes/min_samples_leaf ∈ {15/200, 63/1000} × {50, 100, 200, 300} iterations, with learning rate 0.1 and l2 = 1. Folds 0 and 4 chose 63/1000 at 100 iterations, folds 2 and 3 chose 63/1000 at 200, and fold 1 chose 15/200 at 300, the edge of the grid.

**Paired comparisons** (`task1_extra_comparisons.csv`)
- A3 − A2 = +0.0129 [+0.0086, +0.0175]
- A2 − A1 = +0.0147 [+0.0102, +0.0194]
- A3 − B5 = +0.0541 [+0.0455, +0.0641]

**Per fold** (`task1_per_fold.csv`): A3 − B0 = +0.100, +0.086, +0.093, +0.075, +0.105 in folds 0–4.

**Per coarse_selection_type** (`task1_per_type.csv`)

| type | n | B0 | B0t − B0 | A3 | A3 − B0 |
|---|---|---|---|---|---|
| Activity | 43 | 0.5042 | −0.0094 [−0.0366, +0.0160] | 0.5775 | +0.0732 [+0.0522, +0.0965] |
| Binding | 12 | 0.4337 | −0.0354 [−0.0654, −0.0095] | 0.4798 | +0.0461 [+0.0095, +0.0822] |
| Expression | 18 | 0.5328 | −0.0028 [−0.0082, +0.0011] | 0.5815 | +0.0486 [+0.0310, +0.0638] |
| OrganismalFitness | 77 | 0.4692 | +0.0114 [−0.0172, +0.0376] | 0.5626 | +0.0934 [+0.0745, +0.1126] |
| Stability | 66 | 0.6503 | −0.0055 [−0.0155, +0.0035] | 0.7721 | +0.1218 [+0.1053, +0.1400] |

**Top 10 weights** (`task1_top_weights.csv`). Each fold fit's z weights are normalised to sum |w| = 1 and then averaged over the 5 folds. For A2, the effective weight is w_z + w_ρ · (that model's median ρ̂).

| rank | A1 model (family) | weight | A2 model (family) | weight |
|---|---|---|---|---|
| 1 | ProSST-4096 (ProSST) | +0.053 | ProSST-4096 (ProSST) | +0.057 |
| 2 | ProSST-1024 (ProSST) | +0.043 | ProSST-1024 (ProSST) | +0.042 |
| 3 | ProSST-2048 (ProSST) | +0.036 | ProSST-2048 (ProSST) | +0.038 |
| 4 | CARP_600K (CARP) | **−0.035** | ProSST-128 (ProSST) | +0.033 |
| 5 | ProSST-128 (ProSST) | +0.034 | RSALOR (RSALOR) | +0.033 |
| 6 | RSALOR (RSALOR) | +0.034 | ProSST-20 (ProSST) | +0.032 |
| 7 | ProSST-20 (ProSST) | +0.032 | PoET (PoET) | +0.031 |
| 8 | ESCOTT (ESCOTT) | +0.030 | VenusREM (VenusREM) | +0.030 |
| 9 | VenusREM (VenusREM) | +0.030 | CARP_600K (CARP) | **−0.029** |
| 10 | ESM2_8M (ESM-2) | **−0.028** | ESCOTT (ESCOTT) | +0.029 |

- The weights are spread out: the top 10 hold only 36–37% of the total |weight|, and 37 (A1) and 39 (A2) of the 95 weights are negative.
- The two tiny models, CARP_600K and ESM2_8M, get **negative** weights. They appear to act as subtractive controls for generic sequence bias; this interpretation is untested.
- A2's per-type shifts are as large as the global weights: their norm is 1.9× for Stability and 0.8–1.2× for the other types (`task1_A2_type_shifts.csv`).

## Task 2: zoo size vs parameters

`task2_zoo_size.csv`, `task2_greedy_orders.csv`, `plots/crossprot/task2_zoo_vs_params.png`. Both panels share the y axis.

| curve | m = 1 | 2 | 3 | 5 | 10 | 20 | 40 | 95 |
|---|---|---|---|---|---|---|---|---|
| **A3 (HEADLINE), ridge greedy order** | 0.557 | 0.582 | 0.599 | 0.612 | 0.621 | 0.627 | 0.628 | 0.627 |
| A3, random subsets (mean of 5) | 0.485 | 0.541 | 0.536 | 0.568 | 0.588 | 0.606 | 0.619 | 0.627 |
| A2 stack, greedy order | 0.535 | 0.561 | 0.577 | 0.590 | 0.604 | 0.611 | 0.613 | 0.614 |
| A2 stack, random subsets (mean of 20) | 0.404 | 0.465 | 0.491 | 0.527 | 0.555 | 0.586 | 0.599 | 0.614 |
| equal-weight average, greedy subsets | 0.535 | 0.557 | 0.574 | 0.538 | 0.557 | 0.541 | 0.533 | 0.522 |
| equal-weight average, random subsets | 0.404 | 0.448 | 0.473 | 0.486 | 0.505 | 0.519 | 0.517 | 0.522 |

- **Panel A, ESM-2:** 8M 0.205, 35M 0.319, 150M 0.401, 650M **0.439**, 3B 0.433, 15B 0.426.
  - A 23× increase in parameters past 650M buys nothing.
  - Adding 4 models picked by the A2 greedy order to VenusREM gives the A3 stack +0.077 (from 0.535 to 0.612).
- **Greedy order:** step 1 is VenusREM in all folds. Steps 2–4 come from ESCOTT or S3F_MSA, then ProSST-4096, then ESM-IF1 or CARP_600K.
- **Whole families:** the order is ProSST, then MSA alignment-based, then ESM-2, then inverse folding. As an A2 stack this gives 0.552 (6 models), 0.590 (14), 0.600 (20) and 0.606 (24).
- **The stack vs the average:** the equal-weight average of the greedy subsets peaks at 3 models (0.574) and then declines to 0.522. Averages of random subsets level off at about 0.52 by m = 20. Every stack keeps improving up to 20–40 models. Learned weights are what make a large zoo useful.

## Task 3: labels on top of the HEADLINE score

`task3_learning_curve.csv`, `task3_gain_over_k0.csv`, `task3_lambda_choices.csv`, `task3_breakeven.csv`, `plots/crossprot/task3_labels_on_top.png`

- **H1** = s + Z·δ: s is the A3 score with its scale fixed at 1, and δ is a ridge on (Blom(y_S) − s_S), centred on the labeled set.
- **H2** is the same, but s gets an OLS-fitted scale clipped at ≥ 0.
- The setup uses R = 20 draws, k ∈ {0, 4, 8, 16, 24, 48, 96}, and assays need n ≥ k + 50. The draws are script 25's (random splits) and script 26's (blocked: labels from 3 of 10 position blocks, evaluation on the other 7).

| split | k | B0 | B2 | H1 | H2 | H1 − B0 | H1 − B2 | H1 − A3 alone (same variants) |
|---|---|---|---|---|---|---|---|---|
| random | 0 | 0.5349 | | 0.6266 | 0.6266 | +0.0917 [+0.0806, +0.1033] | | |
| random | 4 | 0.5349 | 0.3828 | 0.6275 | 0.5546 | +0.0926 [+0.0816, +0.1043] | +0.2446 | +0.0009 [+0.0004, +0.0015] |
| random | 8 | 0.5348 | 0.4918 | 0.6291 | 0.5988 | +0.0943 [+0.0833, +0.1061] | +0.1373 | +0.0026 [+0.0016, +0.0038] |
| random | 16 | 0.5335 | 0.5600 | 0.6310 | 0.6237 | +0.0975 [+0.0866, +0.1088] | +0.0710 | +0.0052 [+0.0025, +0.0080] |
| random | 24 | 0.5335 | 0.5887 | 0.6381 | 0.6366 | +0.1046 [+0.0941, +0.1161] | +0.0495 | +0.0123 [+0.0084, +0.0166] |
| random | 48 | 0.5335 | 0.6237 | 0.6521 | 0.6521 | +0.1185 [+0.1069, +0.1312] | +0.0283 | +0.0261 [+0.0198, +0.0334] |
| random | 96 | 0.5334 | 0.6525 | 0.6686 | 0.6690 | +0.1352 [+0.1234, +0.1482] | +0.0161 | +0.0429 [+0.0357, +0.0511] |
| blocked | 4 | 0.5347 | 0.3582 | 0.6261 | 0.5485 | +0.0914 [+0.0813, +0.1023] | +0.2679 | +0.0003 [+0.0001, +0.0004] |
| blocked | 8 | 0.5346 | 0.4632 | 0.6272 | 0.5955 | +0.0927 [+0.0822, +0.1037] | +0.1640 | +0.0005 [+0.0001, +0.0009] |
| blocked | 16 | 0.5318 | 0.5277 | 0.6262 | 0.6151 | +0.0944 [+0.0843, +0.1053] | +0.0985 | +0.0018 [+0.0005, +0.0032] |
| blocked | 24 | 0.5345 | 0.5542 | 0.6297 | 0.6228 | +0.0952 [+0.0852, +0.1061] | +0.0755 | +0.0029 [+0.0010, +0.0052] |
| blocked | 48 | 0.5334 | 0.5798 | 0.6305 | 0.6293 | +0.0971 [+0.0870, +0.1080] | +0.0507 | +0.0050 [+0.0017, +0.0085] |
| blocked | 96 | 0.5368 | 0.5992 | 0.6400 | 0.6398 | +0.1032 [+0.0924, +0.1145] | +0.0408 | +0.0088 [+0.0042, +0.0140] |

- **Assays included:**
  - random splits: 216 at k ≤ 8, 215 from k = 16 on;
  - blocked splits: 214, 214, 213, 213, 212 and 200 as k rises from 4 to 96.
- **Smallest k that beats B0 with CI > 0:** k = 0 for H1 and H2, under both split types.
- **Smallest k that beats B2:** k = 4.
- **λ choices** (`task3_lambda_choices.csv`):
  - λ is heavy at small k (1,000–3,162 for k ≤ 8), so the A3 score dominates.
  - It falls to 100 by k = 48.
  - Without the OLS scale, H2 at k = 4 refits s's scale from 4 labels, which costs −0.072 (random) and −0.077 (blocked) against A3 alone.

## Deviations and choices not fixed by the brief

1. **New UniProt-grouped folds,** described above, because the v2 folds leak proteins across folds.
2. **Run with `py -3.13 -P`, not `-I`.** `-I` hides the user-site scikit-learn install. `-P` still keeps the script's folder off `sys.path`.
3. **Inner CV:**
   - It uses 3 UniProt-grouped inner folds, shared by A1, A2 and A3. The cost of HistGradientBoosting set this; ridge would have run with 5.
   - Inner-CV scores are measured on the capped rows (≤ 5,000) of the inner held-out assays.
   - The headline is the method with the best mean of the per-outer-fold inner-CV optimum.
4. **Small A3 grid:** 2 tree shapes × 4 iteration counts. Two chosen values sit at a grid edge: A2's λ_t = 10 (smallest) in all folds, and A3's 300 iterations in fold 1 (largest). A wider grid might do slightly better. It would not reverse the headline, which leads A2 by 0.013 in every fold.
5. **Variant features for multi-mutants:** wild-type and mutant aa come from the first listed substitution; BLOSUM62 and relative position are averaged over all substitutions.
6. **Task 2, ridge curves:**
   - The A2 curves follow the brief exactly: 20 random subsets per m, a greedy forward order, and a whole-family order.
   - Both orders are greedy on the training folds. The criterion is the in-sample mean per-assay Spearman on ≤ 1,000 capped rows per training assay, with the fold's chosen λ held fixed.
   - Families are plotted at the mean model count over folds.
7. **Task 2, HEADLINE curves are reduced.** A3 is the HEADLINE, and the full design would need about 1,000 boosting refits plus thousands more for an A3-native greedy search. So:
   - A3 is shown with **5** random subsets per m (not 20);
   - it uses the **A2 greedy order** rather than its own;
   - it has no whole-family curve;
   - each fit uses the fold's chosen A3 configuration;
   - its m = 95 point is A3 itself.
8. **Task 3 λ choice without leakage.**
   - Choosing λ for test fold f uses training-fold assays. Their A3 scores come from the **inner-CV** models for fold f, which never saw fold f or the assay's own protein. Using their own test-fold models would have leaked fold f's proteins into the choice.
   - For selection only, those runs are scored on at most 5,000 held-out variants. Test evaluation always uses all held-out variants.
9. **"Smallest k that beats B0" is trivially 0,** so the more useful number is the paired gain over A3 alone. It compares, on the same held-out variants, s alone with s plus the labels (the last column of the Task 3 table).
10. **Reproducibility:** each stage ran once, so there is no byte-identical second run. Earlier IMLO reports did run twice.
11. **Sequence homologs:** the hard rule is on UniProt IDs. 7 cross-fold protein pairs still share more than 20% of 8-mers: DLG4 human/rat, UBE4B human/mouse, HRAS/KRAS, two influenza NP pairs, HIV env and GFP-like. The sensitivity check that drops all 13 proteins leaves the result unchanged (`task1_homolog_sensitivity.csv`).

## What this does and does not show

- A blend learned on other proteins transfers to a new protein with no labels, and beats any single model chosen the same way by about 0.09 Spearman. That is about the gain script 26 got from 48 labels.
- Most of the gain comes from a fixed linear weighting (A1), with useful contributions from the selection type and per-model reliability (A2). Variant-level features and nonlinearity (A3) add another 0.013.
- The Stability gain (+0.12) is partly a platform effect. 64 of the 66 Stability assays come from one cDNA-display study (Tsuboyama), so a held-out protein almost always shares its assay with training proteins. Outside Stability the gain is +0.079.
- Labels on the target add little over the A3 score until about 24–48 labels, and almost nothing for new positions (blocked splits).
- The assumption behind all of this: a new protein comes from a similar mix of assay types, organisms and model scores as ProteinGym. That was not tested outside ProteinGym.

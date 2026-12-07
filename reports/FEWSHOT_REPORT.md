# IMLO few-shot stacking report

## Frozen choices (written before any result existed)

**Prior art.** FSFP, Metalic, PRIMO, PsiFit and Kermut are existing few-shot fitness methods. The method tested here has **not** been compared against any of them.

**Data and reuse**
- Data: `raw/zero_shot_substitutions_scores.zip`, read one assay at a time with script 13's `read_assay` (imported read-only). It is called with the model list plus `mutant`, which `read_assay`'s column filter already allows.
- Label = `DMS_score`. `DMS_bin_score` is never read.
- 216 assays (script 13's set). Folds = the five v2 folds from `results/theory_fit_v2/deployment_per_assay.csv`, as in script 13.
- Imported from `scripts/13_labelfree.py` via importlib, with bytecode writing disabled: `read_assay`, `zscore`, `spectral`, `FAMILIES`. The model list (95, family order) and orientation come from `results/labelfree/inventory.csv`. No model is flipped there.
- Training-fold per-model Spearman, used for choosing B0 and for B1 tie-breaks, comes from `results/labelfree/per_assay_model_spearman.csv`.
- All CSVs are read with `float_precision="round_trip"`.

**Features**
- Per assay, Z = z-score of each oriented model over all variants (script 13 `zscore`; no labels).
- w0(c) = `spectral(corrcoef(Z))`. s0_c = Z w0(c).
- s0_d = Fz rho_f, where Fz = re-standardized family means and rho_f = `spectral(corrcoef(Fz))`, exactly as script 13 `pass2`.

**Budgets and draws**
- k in {0, 8, 16, 24, 48, 96}. An assay enters budget k only if n_variants >= k + 50.
- R = 20 label sets per assay and k, drawn without replacement with `default_rng([0, assay_index, k])`. Draws are independent across k.
- The same draws are used by every method.
- Held-out set = all unlabeled variants. Metric = Spearman (average ranks for ties) between prediction and DMS_score on the held-out variants, averaged over the 20 draws, then over assays (unweighted).
- Labels are converted to normal scores within the labeled set (Blom: Phi^-1((r - 3/8)/(k + 1/4))) before any fitting.

**Methods (k > 0)**
- **B0:** the best single model on the training folds, per test fold, as in script 13 (argmax of mean training-fold Spearman). No labels.
- **B1:** the model with the highest Spearman on the k labels. Exact ties go to the higher training-fold mean Spearman.
- **B2:** ridge on the 95 z-scores. Features and target are centered on the labeled set; solved in dual form.
- **B3:** ridge on [VenusREM z-score, one-hot of mutated position, one-hot of substituted amino acid]. One-hots are summed over colon-separated mutations. Same centering, one penalty on all features as the brief specifies (Hsu et al. penalise the density feature less; not done here).
- **M1c (primary):** c = OLS slope (with intercept) of y on s0_c over the labels. Then delta = ridge of the residual y - c s0_c on Z (centered on the labeled set). Prediction = c s0_c + Z delta.
- **M1d:** the same with s0_d.
- **lambda grid** for B2, B3, M1c, M1d: 10^-1, 10^-0.5, ..., 10^5 (13 values). M1c and M1d also get lambda = infinity (prediction = c s0).
- **Tuning:** for each k and each test fold, one lambda per method = argmax of the mean held-out Spearman over the four training folds' eligible assays. An assay's own labels only fit its own weights.
- **Check:** at lambda = infinity, M1c's Spearman equals sign(c) x Spearman(s0_c) on every draw (asserted). The share of draws with c <= 0 is reported.

**k = 0 sanity**
- B0 = script 13 (a); spectral = (c); family-aware = (d), on all variants of all 216 assays.
- Assert that each mean agrees with script 13's `task1_4_heldout.csv` (0.534857 / 0.526659 / 0.528837) within 0.002, or stop.
- At k = 0, M1c := (c) and M1d := (d), the pure prior. B1, B2 and B3 are undefined without labels.

**Inference**
- 2,000 UniProt-clustered bootstrap resamples, seed 0 (`SeedSequence(0)` children). Each resample draws the UniProt IDs present among the eligible assays at that k with replacement and keeps all their assays. CIs are 2.5/97.5 percentiles.
- lambda choices are held fixed across resamples. The G7 "best baseline" is re-chosen inside each resample, as below.

**G7 point estimate.** For each test fold, the best baseline among B0–B3 at k = 48 is the one with the highest mean on that fold's training-fold assays. Its values on the test-fold assays give a per-assay "best baseline" series. G7 = mean over assays of (M1c - best baseline).

**G7 bootstrap.** In each resample the per-fold choice is repeated using resample-weighted training-fold means. The difference is then averaged with the same resample weights.

**G7b**
- Break-even = the smallest k where the M1c - B0 CI lies entirely above 0.
- Beats-all = the smallest k where the CIs of M1c minus each of B0, B1, B2 and B3 all lie above 0.
- For the interpretation rule, "M1c beats B0 at k >= 24" means the M1c - B0 CI is above 0 at each of k = 24, 48 and 96.

**Design (G8, M1c, k = 48)**
- X = the first r = 10 principal-component scores of the column-centered Z (per assay, scores only).
- Greedy D-optimal: maximise logdet(X_S'X_S + eps I) with eps = 1e-6; each step adds the variant with the largest x'A^-1 x.
- Greedy V-optimal: minimise mean_i x_i'A^-1 x_i over all variants; each step adds the variant with the largest x'A^-1 M A^-1 x / (1 + x'A^-1 x), M = X'X/n.
- Ties go to the lowest index. Deterministic, one draw each.
- M1c uses the k = 48 lambda already chosen for that fold on random draws (not re-tuned).
- Compared with M1c's mean over the 20 random draws, paired per assay.
- Outlier check: the median Mahalanobis distance (in the 10-PC space) of the selected variants vs all variants is reported.

**Run.** CPU, 2 worker processes, BLAS threads = 1 per worker. The full script runs twice from scratch, and the md5 of every CSV is compared.

**Gates (copied unchanged from the brief)**

- G7 (primary): at k = 48, M1c's mean Spearman minus the BEST of {B0, B1, B2, B3} (the best is determined per bootstrap resample's training folds in the same way as the point estimate, not by peeking at the test result) is >= +0.02, with a UniProt-clustered CI whose lower bound is above 0.
- G7b (descriptive): the break-even budget, the smallest k at which M1c beats B0 with a CI excluding zero, and the smallest k at which it beats all four baselines.
- G8 (design): D-optimal or V-optimal beats random selection at k = 48 for M1c by a CI that excludes zero. Report either way.

**Frozen interpretation (copied from the brief)**

- G7 pass: this is a main result. The paper becomes a label-budget paper with the spectral prior as the mathematical core.
- G7 fail but M1c beats B0 at k >= 24: appendix material only.
- G7 fail and M1c does not beat B0 at k >= 24: drop it. The plateau paper stands.

---

**G7 FAIL.** At k = 48, M1c minus the best baseline (B2, unshrunk ridge, chosen in all 5 folds) = **-0.0003 [-0.0006, -0.0001]** (215 assays). The required margin was >= +0.02 with CI > 0.

**G7b.** Break-even (M1c > B0 with CI > 0) is reached at **k = 16**: +0.0255 [+0.0153, +0.0361]. M1c **never beats all four baselines**: it does not beat B2 at any k.

**G8 FAIL.** At k = 48, D-optimal minus random = -0.0151 [-0.0216, -0.0089]: D-optimal is worse. V-optimal minus random = -0.0001 [-0.0051, +0.0047].

**Frozen interpretation.** G7 failed, but M1c beats B0 with CI > 0 at each of k = 24, 48 and 96, so this is **appendix material only**. M1c minus B2 is at or below 0 at every k = 8–96: -0.0030 to -0.0002, with the CI including 0 only at k = 24. So the spectral prior adds nothing measurable beyond unshrunk ridge on the 95 z-scores.

**Reproducibility and sanity**
- Two from-scratch runs gave identical md5 for all 8 CSVs.
- k = 0 reproduces script 13 exactly (|diff| = 0.000000 for B0, (c) and (d); see `sanity_k0.csv`).
- B0 = VenusREM in all 5 folds.
- The lambda = infinity check (M1c = sign(c) x spectral) passed on every draw.

## Assays per budget (`n_assays_per_k.csv`)

k = 0 and k = 8 use 216 assays. k = 16, 24, 48 and 96 use 215; NPC1_HUMAN_Erwood_2022_RPE1 has fewer than k + 50 variants. All budgets have 186 proteins.

## Learning curve: mean held-out Spearman [95% UniProt-clustered CI] (`learning_curve.csv`)

| Method | k = 0 | 8 | 16 | 24 | 48 | 96 |
|---|---|---|---|---|---|---|
| B0 VenusREM zero-shot | 0.5349 [0.5118, 0.5570] | 0.5348 [0.5126, 0.5578] | 0.5335 [0.5119, 0.5559] | 0.5335 [0.5102, 0.5543] | 0.5335 [0.5113, 0.5564] | 0.5334 [0.5116, 0.5554] |
| B1 label-selected single | | 0.4710 [0.4498, 0.4927] | 0.5084 [0.4879, 0.5299] | 0.5311 [0.5092, 0.5522] | 0.5627 [0.5412, 0.5836] | 0.5826 [0.5626, 0.6032] |
| B2 unshrunk ridge (95) | | 0.4918 [0.4643, 0.5188] | 0.5600 [0.5372, 0.5833] | 0.5887 [0.5651, 0.6107] | 0.6237 [0.6011, 0.6456] | 0.6525 [0.6323, 0.6742] |
| B3 augmented ridge | | 0.4557 [0.4274, 0.4841] | 0.5164 [0.4916, 0.5417] | 0.5362 [0.5108, 0.5589] | 0.5576 [0.5331, 0.5816] | 0.5810 [0.5567, 0.6055] |
| **M1c spectral prior + ridge** | 0.5267 [0.5046, 0.5473] (= (c)) | 0.4888 [0.4611, 0.5161] | 0.5590 [0.5364, 0.5821] | 0.5885 [0.5651, 0.6100] | 0.6234 [0.6009, 0.6450] | 0.6524 [0.6322, 0.6740] |
| M1d family-aware prior + ridge | 0.5288 [0.5072, 0.5493] (= (d)) | 0.4910 [0.4635, 0.5179] | 0.5600 [0.5376, 0.5831] | 0.5892 [0.5659, 0.6108] | 0.6238 [0.6015, 0.6456] | 0.6526 [0.6324, 0.6742] |
| M1c at lambda = infinity (c x s0) | | 0.4509 [0.4206, 0.4811] | 0.4968 [0.4711, 0.5223] | 0.5154 [0.4909, 0.5379] | 0.5217 [0.4984, 0.5445] | 0.5244 [0.5024, 0.5465] |

**Lambda chosen on the training folds** (`lambda_choices.csv`)
- B2, M1c and M1d: lambda = 100 in every fold at every k, except M1c at k = 8, fold 2: 31.6. Lambda = infinity (prior only) was never chosen.
- B3: 100 to 1e5 at k = 8 (1e5 is the grid edge, in fold 1); 31.6 at k = 16 and 24; 10 at k = 48; 3.16 to 10 at k = 96.
- Share of draws with c <= 0 (M1c's scalar on the prior has the wrong sign): k = 8: 9.5%; k = 16: 4.5%; k = 24: 2.0%; k = 48: 0.95%; k = 96: 0.42%. This is why prior-only M1c sits below the zero-shot spectral rule.

## G7 at k = 48 (`gate_g7.csv`)

| M1c | Best baseline (B2 in folds 0–4) | M1c - best [clustered CI] | Pass (>= +0.02 and CI > 0) |
|---|---|---|---|
| 0.6234 | 0.6237 | -0.0003 [-0.0006, -0.0001] | **No** |

## Paired differences by budget (`breakeven.csv`)

| k | M1c - B0 | M1c - B1 | M1c - B2 | M1c - B3 | M1d - M1c |
|---|---|---|---|---|---|
| 8 | -0.0460 [-0.0602, -0.0321] | +0.0177 [+0.0081, +0.0273] | -0.0030 [-0.0051, -0.0011] | +0.0331 [+0.0194, +0.0472] | +0.0022 [+0.0003, +0.0041] |
| 16 | +0.0255 [+0.0153, +0.0361] | +0.0506 [+0.0433, +0.0575] | -0.0010 [-0.0021, -0.0000] | +0.0426 [+0.0318, +0.0534] | +0.0010 [+0.0003, +0.0017] |
| 24 | +0.0550 [+0.0452, +0.0657] | +0.0574 [+0.0519, +0.0631] | -0.0002 [-0.0009, +0.0005] | +0.0523 [+0.0427, +0.0620] | +0.0008 [+0.0002, +0.0013] |
| 48 | +0.0899 [+0.0792, +0.1004] | +0.0607 [+0.0545, +0.0666] | -0.0003 [-0.0006, -0.0001] | +0.0658 [+0.0572, +0.0752] | +0.0004 [+0.0001, +0.0008] |
| 96 | +0.1189 [+0.1080, +0.1306] | +0.0698 [+0.0637, +0.0759] | -0.0002 [-0.0003, -0.0000] | +0.0713 [+0.0621, +0.0808] | +0.0002 [-0.0000, +0.0004] |

## Design comparison at k = 48, M1c (`design_comparison.csv`; 215 assays)

| Selection | Mean Spearman [CI] | Minus random [CI] |
|---|---|---|
| Random (mean of 20 draws) | 0.6234 [0.6009, 0.6450] | |
| Greedy D-optimal (10 PCs) | 0.6083 [0.5859, 0.6303] | -0.0151 [-0.0216, -0.0089] |
| Greedy V-optimal (10 PCs) | 0.6233 [0.6007, 0.6448] | -0.0001 [-0.0051, +0.0047] |

**Outlier check.** The median Mahalanobis distance (10-PC space) of the selected variants, relative to the median of all variants, averages 2.23x for D-optimal and 1.87x for V-optimal. D-optimal picks outlying variants, and it hurts rank correlation significantly. M1c's c <= 0 occurred in 0.9% of assays under D-optimal labels and 0% under V-optimal labels.

## Deviations

1. **Tied labels at k = 8.** CCDB_ECOLI_Tripathi_2016 has only 8 distinct DMS_score values. In 2 of its 20 k = 8 draws all 8 labels were equal, so every fitted method (B2, B3, M1c, M1d) predicted an exactly constant vector, and Spearman was undefined (NaN).
   - The first run therefore reported NaN for those methods at k = 8. NaN also corrupted their k = 8 lambda choice, because argmax treats NaN as the maximum.
   - Fix: a constant prediction is scored as Spearman 0 (no ranking information), with an assertion that no other NaN occurs.
   - No other k had a tied draw. Results at k = 0 and k = 16–96 were unchanged by the fix (G7 and G8 identical). Both final runs use the fixed script.
2. **Loader.** Script 13's `read_assay` was imported unchanged and called with `MODELS + ["mutant"]` to obtain the mutant strings for B3. Nothing was copied from script 13.
3. **Bootstrap and tuning.** lambda is held fixed across bootstrap resamples, and only the G7 best-baseline choice is redone per resample, as frozen. The k = 8 lambda for B3 hit the top of the grid (1e5) in one fold.
4. **Figure title.** The learning-curve title says 216 assays. k = 16–96 use 215 (see the table above).
5. **Not compared to prior art.** FSFP, Metalic, PRIMO, PsiFit and Kermut were not run. B3 follows the brief's feature definition, with one penalty for all features. The published augmented baseline penalises the density feature less, so B3 may understate that baseline.

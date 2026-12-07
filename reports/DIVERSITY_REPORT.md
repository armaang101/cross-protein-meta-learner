# IMLO diversity / sparse-stack report

## Frozen choices (written before any result existed)

None of this was compared with published few-shot methods (FSFP, Metalic, PRIMO, PsiFit, Kermut). B3 in script 25 follows the brief's single-penalty definition and may understate the published augmented baseline.

**Reuse**
- Imported read-only from `scripts/25_fewshot_stack.py` via importlib, with bytecode writing disabled: `load` (script 13 `read_assay` + z-score + spectral w0), `blom`, `spearman_cols`, `dual_ridge`, `onehots` regex `MUT`, `MODELS`, `FAMILIES` (25 families, via script 13), `LAMS`.
- Ridge for every evaluated model uses `dual_ridge` at lambda = 100 (grid index 6), script 25's B2 choice in every fold and k. It is not re-tuned.
- Folds, assay order, UniProt clusters, B0 choice (VenusREM in all folds) and training-fold mean Spearman come from the same files as script 25. Every CSV is read with `float_precision="round_trip"`.
- Random label draws: `default_rng([0, assay_index, k])`, R sequential draws of `choice(n, k, replace=False)`, exactly as script 25, so draws 1–5 are the first 5 of its 20. Eligibility: n >= k + 50.
- Spearman uses average ranks. A prediction that is exactly constant (all labels tied) scores 0, as in script 25's deviation 1.
- Seed 0, 2,000 UniProt-clustered bootstrap resamples (resample UniProt IDs among the eligible assays, keep all their assays), 2.5/97.5 percentile CIs.
- Two from-scratch runs, md5 of every CSV compared. CPU, 2 worker processes with 1 BLAS thread each.

**Sanity.** B0 and B2 at k = 48 with R = 20 must reproduce script 25 (0.533526 and 0.623723) within 0.001, or stop.

**Selection step (Task 1 and Task 2b), used only for choosing models**
- R = 5 draws (the first 5 of the 20).
- Held-out set for selection = a fixed pool per assay and k: up to 1,000 variants, drawn with `default_rng([0, assay_index, k, 2])` from the variants in none of the 5 labeled sets (all of them if fewer). This is a runtime approximation that affects only which models are chosen.
- Ridge in selection uses an equivalent batched primal solver (centered, lambda = 100). It is asserted equal to `dual_ridge` on test cases.
- Greedy forward selection, separately for each test fold. Each step adds the model with the highest mean selection Spearman over that fold's four training folds' eligible assays. Ties go to the lower model index.
- Paths run up to m = 12 for k in {16, 48, 96}.

**Final evaluation.** R = 20 draws, all held-out variants, test-fold assays only (each assay is scored with the subset chosen for its own fold).

**Task 1**
- Per k in {16, 48, 96} and m in {1, 2, 3, 5, 8, 12}, plus B2 (95) and B0, report:
  - mean Spearman [CI];
  - m-stack minus B2 [CI];
  - retained fraction = (mean rho_m - mean rho_B0) / (mean rho_95 - mean rho_B0), with the bootstrap CI of that ratio.
- Chosen models (name and family) per fold go to `chosen_models.csv`.
- **G9 reading:** both mean rho_5 >= mean rho_95 - 0.015 (point estimates) and rho_5 - rho_B0 >= 0.06 (point estimate) with its CI lower bound > 0.

**Task 2 (k = 48, m = 5)**
- (a) The unrestricted greedy 5-subset from Task 1.
- (b) The greedy 5-subset restricted to one family, for each of the 8 families with at least 5 models: MSA alignment-based, Tranception/TranceptEVE, ESM-2, ProGen2, ProGen3, xTrimoPGLM, ProtSSN, ProSST. ProGen2 has exactly 5 models, so its "subset" is the whole family.
  - "Best single-family subset" for G10 = per test fold, the family with the highest selection-step training-fold mean at m = 5. It is held fixed across bootstrap resamples.
  - The family that is best by test-fold mean is reported descriptively only (it peeks).
- (c) 200 random 5-model subsets drawn once from all 95 with `default_rng([0, 26, 3])`, the same 200 for every assay. For each subset, mean over assays; report the mean over the 200 subsets and their 5th/95th percentiles.
- (d) **Fallback (pre-stated deviation).** The single best model on the training folds is VenusREM, which is alone in its family, so "best model plus 4 nearest relatives in the same family" is impossible as written. (d) is instead the best training-fold model among families with at least 5 models, plus the 4 members of its family closest to it in training-fold mean Spearman (per fold).
- Residual correlation for the (a) and (b) subsets: per assay, script 13's partial-Spearman matrix (ranks of all 95 z-scores and of DMS_score, all variants, residualised on the DMS ranks). Take the mean over the pairs of the subset chosen for that assay's fold, then the mean over assays, with a clustered CI.
- **G10 reading:** mean over assays of (a) - (best single family) >= 0.01 with CI lower bound > 0.

**Task 3 (blocked splits, k = 48)**
- Per assay, sort the unique mutated positions (from `mutant`) and cut them into 10 contiguous blocks (`np.array_split`). Each variant's block is that of its smallest mutated position.
- Per draw (`default_rng([0, assay_index, 48, 1])`, R = 20): choose 3 of the 10 blocks without replacement. Label k = 48 variants drawn from those blocks' variants. Hold out every variant in the other 7 blocks. Unlabeled variants inside the 3 chosen blocks are not scored.
- Excluded assays: fewer than 10 unique positions, or any of the 20 drawn triples holding fewer than 48 variants. The count is reported.
- Methods: B0, B2 (95, lambda = 100), and the m = 5 stack, using the fold's subset from the random-split selection (not reselected).
- The same methods under random splits on the same eligible assays are reported alongside.
- **G11 reading:** blocked B2 - B0 >= 0.04 with CI lower bound > 0.

**Task 4 (diagnostic, k = 48, R = 20 random draws)**
- beta = B2's weight vector on the 95 z-scores. w0 = spectral weights (c). v1 = top eigenvector of the centered labeled-set Zs'Zs.
- Report cos(beta, w0) (signed), |cos(beta, v1)| and |cos(w0, v1)| (eigenvector sign is arbitrary).
- Per-assay mean over draws, then the median over assays, with a clustered bootstrap CI of the median.
- Deflation: remove the v1 direction from all features (Z - (Z v1) v1'), refit ridge at lambda = 100, and report the deflated mean rho and the retained fraction of B2's gain over B0 [CI].

**Gates (copied unchanged from the brief)**

GATE G9 (frozen): at k = 48, the m = 5 stack satisfies BOTH rho_5 >= rho_95 - 0.015 AND rho_5 - rho_B0 >= +0.06 with a clustered CI above zero.

GATE G10 (frozen): (a) minus the best single-family subset in (b) is >= +0.01 with a clustered CI above zero. Pass means diversity across families is doing the work. Fail means a single family is enough, and the diversity claim is dropped.

GATE G11 (frozen): under blocked splits, B2 minus B0 is >= +0.04 with a clustered CI above zero. If it is not, say plainly that the +0.09 gain depends on random splits.

**Frozen interpretation (copied from the brief)**

- G9 pass + G10 pass + G11 pass: a coherent story exists (scale saturates, diversity helps, a few labels unlock it).
- G11 fail: the few-shot gain is a random-split artifact. Drop the few-shot section.
- G10 fail: keep the sparse-stack result but drop the diversity claim.
- G9 fail: the gain needs most of the 95 models, which makes it impractical. Say so.

---

**G9: FAIL.** At k = 48, rho_5 = 0.5951, short of rho_95 - 0.015 = 0.6087. rho_5 - rho_B0 = +0.0615 [+0.0536, +0.0701] passes the second condition, but both are required.
**G10: PASS.** (a) minus the best single-family subset (ProSST, chosen on training folds in all 5 folds) = +0.0452 [+0.0342, +0.0565].
**G11: PASS.** Under position-blocked splits, B2 - B0 = +0.0464 [+0.0373, +0.0562] on 212 assays.

**Frozen interpretation applied.** G9 fails, so the full B2 gain needs most of the 95 models, which makes it impractical with a handful of models. G10 and G11 pass: diversity across families does carry the 5-model stack, and the few-shot gain is not purely a random-split artifact. Blocked splits do roughly halve it, from +0.0890 to +0.0464 on the same assays.

## Reproducibility and sanity

- Two from-scratch runs. All six CSVs are md5-identical (REPRO_OK). Wall time: 42 min for run 1, 58 min for run 2, each on 2 workers.

| file | md5 |
|---|---|
| blocked_splits.csv | 8a40ad19be41fe155d6a688fdd55a233 |
| chosen_models.csv | fd95f16dda9812ef8c19518326607b2d |
| diversity_compare.csv | 4641a4149e31cd35f15e89e5dad61029 |
| gates.csv | 239eeb55273d6fed5bce99fd618dc1a1 |
| sparse_stack.csv | 690599dfe297c593557918aedacc6052 |
| spectral_diag.csv | f9d79e7bb685f7de93e56c6e8eb98363 |

- Sanity: at k = 48, B0 = 0.533526 and B2 = 0.623723. Both are identical to script 25 (absolute difference 0.0 for each).
- The primal ridge solver used in selection was asserted equal to `dual_ridge` before selection started; the assert passed.

## Task 3: position-blocked splits (k = 48, R = 20)

Eligible: 212 of 215 assays (one more assay, with n < 98, is ineligible at k = 48 for every task). Excluded: 2 assays with fewer than 10 unique positions, and 1 assay where a drawn triple of blocks held fewer than 48 variants.

| split | B0 | B2 (95) | m = 5 stack | B2 - B0 | m5 - B0 | m5 - B2 |
|---|---|---|---|---|---|---|
| blocked | 0.5334 [0.5110, 0.5544] | 0.5798 [0.5578, 0.6011] | 0.5827 [0.5603, 0.6047] | +0.0464 [+0.0373, +0.0562] | +0.0493 [+0.0410, +0.0580] | +0.0029 [-0.0030, +0.0088] |
| random (same 212 assays) | 0.5365 [0.5141, 0.5579] | 0.6255 [0.6036, 0.6465] | 0.5968 [0.5751, 0.6179] | +0.0890 [+0.0789, +0.0999] | +0.0603 [+0.0527, +0.0686] | -0.0287 [-0.0350, -0.0222] |

- Blocked minus random for (B2 - B0) = -0.0426 [-0.0488, -0.0362]. About half of B2's random-split gain does not transfer to unseen position blocks.
- Under blocked splits, the 5-model stack loses only 0.014 (0.5968 to 0.5827), while B2 loses 0.046. The two end up level: m5 - B2 = +0.0029, with a CI spanning 0. Descriptive only; no gate is defined on it.
- Figure: `plots/diversity/blocked_vs_random.png`.

## Task 1: sparse stacks (random splits, R = 20, 215 assays)

Mean Spearman [CI]; difference from B2 [CI]; retained fraction of B2's gain over B0 [CI].

| k | subset | mean rho | minus B2 | retained |
|---|---|---|---|---|
| 16 | B0 | 0.5335 [0.5113, 0.5560] | -0.0265 [-0.0367, -0.0157] | 0 |
| 16 | m = 1 | 0.5082 [0.4824, 0.5348] | -0.0518 [-0.0633, -0.0403] | -0.96 [-1.66, -0.64] |
| 16 | m = 2 | 0.5349 [0.5095, 0.5610] | -0.0251 [-0.0373, -0.0135] | 0.05 [-0.31, 0.37] |
| 16 | m = 3 | 0.5604 [0.5367, 0.5851] | +0.0004 [-0.0073, +0.0078] | 1.02 [0.78, 1.42] |
| 16 | m = 5 | 0.5720 [0.5477, 0.5975] | +0.0120 [+0.0043, +0.0194] | 1.45 [1.13, 2.11] |
| 16 | m = 8 | 0.5815 [0.5579, 0.6063] | +0.0215 [+0.0151, +0.0280] | 1.81 [1.45, 2.60] |
| 16 | m = 12 | 0.5834 [0.5603, 0.6082] | +0.0234 [+0.0177, +0.0290] | 1.88 [1.52, 2.68] |
| 16 | B2 (95) | 0.5600 [0.5364, 0.5840] | 0 | 1 |
| 48 | B0 | 0.5335 [0.5119, 0.5557] | -0.0902 [-0.1007, -0.0803] | 0 |
| 48 | m = 1 | 0.5313 [0.5085, 0.5541] | -0.0925 [-0.1031, -0.0826] | -0.03 [-0.04, -0.01] |
| 48 | m = 2 | 0.5618 [0.5404, 0.5835] | -0.0619 [-0.0709, -0.0535] | 0.31 [0.24, 0.38] |
| 48 | m = 3 | 0.5825 [0.5614, 0.6041] | -0.0412 [-0.0489, -0.0341] | 0.54 [0.48, 0.60] |
| 48 | **m = 5** | **0.5951 [0.5743, 0.6169]** | **-0.0287 [-0.0351, -0.0226]** | **0.68 [0.63, 0.74]** |
| 48 | m = 8 | 0.6049 [0.5839, 0.6262] | -0.0189 [-0.0244, -0.0139] | 0.79 [0.74, 0.84] |
| 48 | m = 12 | 0.6121 [0.5911, 0.6334] | -0.0116 [-0.0159, -0.0074] | 0.87 [0.83, 0.91] |
| 48 | B2 (95) | 0.6237 [0.6027, 0.6458] | 0 | 1 |
| 96 | B0 | 0.5334 [0.5101, 0.5542] | -0.1191 [-0.1310, -0.1083] | 0 |
| 96 | m = 1 | 0.5328 [0.5096, 0.5538] | -0.1197 [-0.1315, -0.1088] | -0.01 [-0.01, -0.00] |
| 96 | m = 2 | 0.5657 [0.5443, 0.5848] | -0.0868 [-0.0971, -0.0773] | 0.27 [0.22, 0.32] |
| 96 | m = 3 | 0.5892 [0.5681, 0.6078] | -0.0634 [-0.0720, -0.0558] | 0.47 [0.42, 0.51] |
| 96 | m = 5 | 0.6002 [0.5785, 0.6197] | -0.0523 [-0.0603, -0.0453] | 0.56 [0.51, 0.60] |
| 96 | m = 8 | 0.6119 [0.5901, 0.6316] | -0.0407 [-0.0472, -0.0347] | 0.66 [0.61, 0.70] |
| 96 | m = 12 | 0.6234 [0.6019, 0.6433] | -0.0291 [-0.0343, -0.0246] | 0.76 [0.72, 0.79] |
| 96 | B2 (95) | 0.6525 [0.6308, 0.6737] | 0 | 1 |

- At k = 48 the 5-model stack keeps 68% of B2's gain; 12 models keep 87%. Even m = 12 is still 0.0116 below B2 (CI excludes 0), so the 0.015 tolerance is first met somewhere between m = 8 and m = 12.
- At k = 96 the gap to B2 widens with more labels: m = 5 keeps 56%. More labels let the full ridge use more models.
- At k = 16, sparse stacks beat B2: m = 5 is +0.0120 [+0.0043, +0.0194] and m = 12 is +0.0234. With 16 labels, ridge on 95 features at fixed lambda = 100 underfits or overfits relative to a small stack. The retained fractions above 1 come from the small denominator (B2 - B0 = 0.026) and are unstable.
- m = 1 is VenusREM (= B0) in every fold and k. Its small deficit vs B0 at k = 48 and 96 is the cost of a ridge rescaling fitted on k labels, which can flip sign on a few draws.
- Figure: `plots/diversity/sparse_stack_vs_m.png`.

**Chosen models, first 5 steps per test fold** (full 12-step paths with families: `results/diversity/chosen_models.csv`):

| k | fold | steps 1–5 |
|---|---|---|
| 16 | 0 | VenusREM, ProSST-4096, ESCOTT, ESM-IF1, ProSST-1024 |
| 16 | 1 | VenusREM, ProSST-1024, S3F_MSA, ProSST-4096, ESM-IF1 |
| 16 | 2 | VenusREM, ProSST-4096, ESCOTT, ProSST-1024, S3F_MSA |
| 16 | 3 | VenusREM, ProSST-1024, S3F_MSA, ESM-IF1, ProSST-4096 |
| 16 | 4 | VenusREM, ProSST-4096, ESCOTT, ESM-IF1, ProSST-1024 |
| 48 | 0 | VenusREM, S3F_MSA, ProSST-4096, ESM-IF1, ESCOTT |
| 48 | 1 | VenusREM, S3F_MSA, ProSST-1024, ESM-IF1, ProSST-4096 |
| 48 | 2 | VenusREM, ESCOTT, ProSST-4096, ESM-IF1, ProSST-1024 |
| 48 | 3 | VenusREM, S3F_MSA, ProSST-4096, ESM-IF1, ESCOTT |
| 48 | 4 | VenusREM, S3F_MSA, ProSST-4096, ESCOTT, ProSST-1024 |
| 96 | 0 | VenusREM, ESCOTT, ProSST-1024, ProtSSN_k10_h1280, MIF |
| 96 | 1 | VenusREM, S3F_MSA, ProSST-1024, ESM-IF1, ESCOTT |
| 96 | 2 | VenusREM, ESCOTT, ProSST-1024, ProtSSN_k10_h1280, MIF |
| 96 | 3 | VenusREM, ESCOTT, ProSST-1024, ProtSSN_k10_h1280, MIF |
| 96 | 4 | VenusREM, ESCOTT, ProSST-1024, ProtSSN_k10_h1280, MIF |

Selection is stable across folds. The k = 48 stacks draw on 5 families from a recurring pool:
- VenusREM
- one or two ProSST sizes
- an MSA/structure hybrid (S3F_MSA, family S2F/S3F)
- inverse folding (ESM-IF1, family "Inverse folding (ESM-IF1, ProteinMPNN, MIF)")
- ESCOTT

None of the large PLM families (ESM-2, ProGen, xTrimoPGLM, Tranception) enters in the first 5 steps at any k.

## Task 2: is it diversity? (k = 48, m = 5, 215 assays)

| subset | mean rho [CI] | (a) minus this [CI] | mean residual corr [CI] |
|---|---|---|---|
| (a) unrestricted greedy | 0.5951 [0.5743, 0.6169] | 0 | 0.568 [0.551, 0.585] |
| (b) MSA alignment-based | 0.4865 [0.4636, 0.5087] | +0.1085 [+0.0938, +0.1252] | 0.761 [0.746, 0.775] |
| (b) Tranception/TranceptEVE | 0.4813 [0.4597, 0.5028] | +0.1137 [+0.0992, +0.1300] | 0.735 [0.719, 0.751] |
| (b) ESM-2 | 0.4745 [0.4472, 0.5028] | +0.1206 [+0.1005, +0.1434] | 0.684 [0.662, 0.705] |
| (b) ProGen2 (whole family) | 0.4367 [0.4137, 0.4583] | +0.1584 [+0.1412, +0.1764] | 0.765 [0.748, 0.781] |
| (b) ProGen3 | 0.4251 [0.4025, 0.4465] | +0.1699 [+0.1526, +0.1891] | 0.717 [0.693, 0.739] |
| (b) xTrimoPGLM | 0.4705 [0.4479, 0.4939] | +0.1246 [+0.1071, +0.1422] | 0.654 [0.635, 0.673] |
| (b) ProtSSN | 0.4694 [0.4452, 0.4941] | +0.1256 [+0.1120, +0.1398] | 0.935 [0.930, 0.940] |
| (b) ProSST | 0.5499 [0.5243, 0.5765] | +0.0452 [+0.0342, +0.0565] | 0.677 [0.663, 0.690] |
| (b) best family, chosen per fold on training folds (ProSST in all 5) | 0.5499 [0.5243, 0.5765] | **+0.0452 [+0.0342, +0.0565]** | |
| (b) best family by test mean (descriptive, peeks): ProSST | 0.5499 | +0.0452 | |
| (c) 200 random 5-subsets: mean of subset means [5th, 95th pct] | 0.5262 [0.4822, 0.5666] | | |
| (d) fallback: ProSST-2048 + 4 nearest ProSST (all folds) | 0.5499 [0.5242, 0.5766] | +0.0451 [+0.0341, +0.0566] | |
| B0 (VenusREM) | 0.5335 [0.5119, 0.5557] | +0.0615 [+0.0536, +0.0701] | |
| B2 (95) | 0.6237 [0.6027, 0.6458] | -0.0287 [-0.0351, -0.0226] | |

- The training-fold choice of best family and the test-fold best agree (ProSST), so G10 does not depend on that choice.
- Only ProSST beats B0 among the single-family stacks (+0.016). Every other family stack is 0.05–0.11 below B0, because no family other than ProSST contains a model near VenusREM's level.
- The unrestricted subset has the lowest mean residual correlation (0.568) of all (a)/(b) subsets. Its members make the least correlated errors after the DMS ranks are removed.
- A random 5-subset averages 0.526, below B0. Picking models matters as much as picking how many.
- (d) is nearly identical to (b) ProSST: it picks the same family, with ProSST-2048 as the anchor.
- Figure: `plots/diversity/diversity_bars.png`.

## Task 4: spectral diagnostic (k = 48, R = 20, 215 assays; medians over assays with clustered CIs)

| quantity | median [CI] | mean |
|---|---|---|
| cos(beta_B2, w0), signed | 0.303 [0.288, 0.326] | 0.306 |
| \|cos(beta_B2, v1)\| | 0.300 [0.283, 0.320] | 0.303 |
| \|cos(w0, v1)\| | 0.989 [0.988, 0.990] | 0.984 |

| deflated ridge (v1 removed from all 95 features, lambda = 100) | mean [CI] |
|---|---|
| mean Spearman | 0.3420 [0.3221, 0.3627] |
| minus B2 | -0.2818 [-0.3002, -0.2642] |
| retained fraction of B2's gain over B0 | -2.12 [-2.58, -1.70] |

Facts only; interpretation is left to the author:
- The spectral weights w0 are almost exactly the top eigenvector of the labeled-set Z'Z (median |cos| 0.989).
- The fitted B2 weights point only loosely along that direction (cos about 0.30).
- Removing the v1 direction from the features drops ridge to 0.342. That is far below B0 (0.534), so none of B2's gain over B0 remains, and the result is worse than the zero-shot baseline.

## Deviations

1. **Task 2(d) fallback (stated before the run).** VenusREM, the best training-fold model, is alone in its family. (d) is therefore the best model among families with at least 5 models (ProSST-2048 in every fold) plus its 4 nearest family members by training-fold mean.
2. **Selection approximation (allowed by the brief, stated before the run).** Selection used R = 5 draws and a fixed held-out pool of up to 1,000 variants per assay. All reported numbers use R = 20 and every held-out variant.
3. **Primal solver in selection.** Selection used a batched primal ridge, asserted equal to `dual_ridge` (assert passed). All evaluation uses `dual_ridge` directly.
4. **lambda fixed at 100** at every k, including k = 16, per the brief. This likely explains why sparse stacks beat B2 at k = 16; no re-tuning was done.
5. **Blocked-split exclusions:** 3 assays (2 with fewer than 10 positions, 1 with a drawn triple holding fewer than 48 variants), leaving 212. `blocked_splits.csv` lists a fourth assay (n < 98); it is ineligible at k = 48 for every task, not only Task 3.
6. **Cosmetic:** in `diversity_bars.png`, three long y-axis labels are cut off at the left edge. The bars and values are correct. The figure was left as produced so that it comes from the reproduced runs.
7. No code fixes were needed after launch. Both runs completed on the first attempt.

Nothing here was compared with published few-shot methods (FSFP, Metalic, PRIMO, PsiFit, Kermut). B3 in script 25 follows the brief's single-penalty definition and may understate the published augmented baseline.

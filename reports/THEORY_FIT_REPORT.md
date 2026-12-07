# Theory fit report: toy capacity model vs ProteinGym ESM-2 (IMLO brief)

Date: 2026-11-26. Script: `scripts/03_theory_fit.py` (seed 0, B = 2,000 assay resamples, runtime 2 min). Log: `results/theory_fit/03_theory_fit_log.txt`.

**Data.** 216 assays × 6 ESM-2 sizes = 1,296 per-assay Spearman values. One assay was dropped because MSA_Neff_L = 0 (`SPG1_STRSG_Olson_2014`, Q1). Quartile labels are the existing ones from `per_assay_per_model_spearman.csv`, giving Q1/Q2/Q3/Q4 = 55/53/55/53 assays.

**Method.**
- All CIs are 95% percentile intervals from the same 2,000 assay resamples.
- Fits use `scipy.optimize.least_squares` with bounds: ln q ∈ [−60, 20], ln s ∈ [−20, 20], ln c0 ∈ [−10, 60], gamma and delta ∈ [−5, 5].
- The full-data fit uses 108 multistarts. Each bootstrap fit is warm-started from the full-data estimate.

## 1. Main fit (k = (c/c0)·N^gamma)

| param | estimate | 95% CI |
|---|---|---|
| gamma | **0.358** | [0.226, 0.566]; 0 of 2,000 draws ≤ 0 |
| c0 | 4.57e7 | [2.38e7, 1.12e8] |
| ln q | **−41.5** | [−60.0 (bound), −17.8]; 31% of draws at the −60 bound |
| s | 3.71 | [3.21, 4.27] |
| RMSE (per-assay rows) | 0.199 | [0.185, 0.210] |

q collapses to about 0. With q ≈ 0 the model has no downturn: the fitted curve rises and then plateaus.
- k* = (s/q)^(1/3) is not identified.
- The implied c* at the median Neff/L is about 1e13.

A profile over fixed ln q (`profile_over_ln_q.csv`) shows what forcing a peak costs:

| fixed ln q | c* at median N | RMSE |
|---|---|---|
| ≤ −20 | ≥ 1.6e10 | 0.1989 |
| −14 | 3.0e9 | 0.2014 |
| −10 | 1.8e9 | 0.2162 |
| 0 | 5.9e8 | 0.2502 |

**Verdict: supports gamma > 0** (CI excludes 0). Gamma here shifts the *rising* part of the curve, not a peak, because the fitted model has none.

## 2. Null comparison (gamma = 0), 5-fold CV over assays

| | held-out RMSE | 95% CI |
|---|---|---|
| free gamma | 0.2008 | [0.1877, 0.2131] |
| gamma = 0 | 0.2056 | [0.1920, 0.2182] |
| free − null (paired) | **−0.0048** | [−0.0098, +0.0001] |

- The free-gamma fit has lower held-out error on 63% of assays.
- Gamma fitted in each of the 5 training folds: 0.358, 0.479, 0.330, 0.343, 0.319.
- The CI is from resampling the held-out assays; the fold fits themselves were not refit per resample.

**Verdict: inconclusive.** The improvement points the right way and gamma > 0 in every fold, but the paired CI just touches 0.

## 3. Variant: s per Neff/L quartile

| param | estimate | 95% CI |
|---|---|---|
| gamma | **0.144** | [0.050, 0.255]; 0.25% of draws ≤ 0 |
| s Q1 / Q2 / Q3 / Q4 | 7.03 / 4.25 / 2.98 / 2.62 | Q1 [4.88, 10.33], Q4 [2.06, 3.41] |
| ln q | −15.7 | [−47.5, −14.7]; 93% of draws have ln q > −20 |
| RMSE | 0.193 | [0.178, 0.204] |

Here q stays finite in most draws, so this variant does have an interior peak.

**Verdict: supports gamma > 0** (gamma about halves but its CI excludes 0).

## 4. Variant: length (k = (c/c0)·N^gamma·L^delta)

| param | estimate | 95% CI |
|---|---|---|
| gamma | **0.292** | [0.109, 0.518]; 0 draws ≤ 0 |
| delta | −0.239 | [−0.692, +0.237] |
| ln q | −48.5 | [−60.0 (bound), −18.3] |
| RMSE | 0.199 | [0.185, 0.210] |

**Verdict: supports gamma > 0 after controlling for length.** Delta is not distinguishable from 0. As in task 1, q collapses.

## 5. Predicted best size c* vs observed peak (quartile median N)

| quartile | median N | observed peak (bootstrap range) | c*, main fit [CI] | nearest size | c*, s-per-quartile [CI] | nearest size |
|---|---|---|---|---|---|---|
| Q1 | 0.59 | 15B (15B–15B) | 8.7e13 [2.9e10, 7e16] | 15B | 8.1e9 [4.3e9, 3.8e14] | 15B |
| Q2 | 16.0 | 650M (650M–15B) | 2.7e13 [1.0e10, 2e16] | 15B | 4.3e9 [3.0e9, 2.1e14] | 3B |
| Q3 | 77.5 | 650M (650M–3B) | 1.5e13 [5.7e9, 8e15] | 15B | 3.0e9 [2.2e9, 1.4e14] | 3B |
| Q4 | 298.7 | 650M (150M–650M) | 9.4e12 [3.7e9, 5e15] | 15B | 2.4e9 [1.9e9, 1.1e14] | 3B |

- "Observed peak" is from `stratified_peaks_summary.csv` (217 assays). It is unchanged on the 216 assays used here.
- Under the main fit, the nearest size is 15B in 100% of draws for Q1 and 93% for Q4.
- Under the s-per-quartile fit, the nearest size is below 15B in 29% of draws for Q1 and 93% for Q4.

**Verdict: main fit does not match the observed peaks.** The s-per-quartile fit gets the direction right (Q1 larger than Q2–Q4). Its level is about one size step too large, and Q4's predicted 3B falls outside Q4's observed bootstrap peak range.

## 6. Collapse (`plots/theory_fit/collapse_gamma0_vs_fitted.png`)

Peak x-position for each quartile, x = log10(c) + gamma·log10(N_median), using the discrete argmax:

| gamma | peak x (Q1, Q2, Q3, Q4) | variance across quartiles (ddof 1) | 95% CI |
|---|---|---|---|
| 0 | 10.18, 8.81, 8.81, 8.81 | 0.465 | [0.310, 0.711] |
| 0.358 (fitted) | 10.09, 9.24, 9.49, 9.70 | 0.130 | [0.026, 0.267] |
| difference | | **−0.335** | [−0.525, −0.153]; fitted < 0 in 98.9% of draws |

In the bootstrap, each draw uses its own fitted gamma. In the figure, the right-panel model curve is the main fit, so it plateaus and does not turn down.

**Verdict: supports gamma > 0** (see the Q1 caveat under Blockers).

## 7. Fit quality (`plots/theory_fit/fit_quality_quartile_curves.png`, `quartile_curves_obs_vs_pred.csv`)

| model | RMSE vs the 24 quartile-mean points | points outside the observed 95% CI |
|---|---|---|
| main (shared s) | 0.050 | 7 / 24 |
| s per quartile | 0.021 | 2 / 24 |

- The main fit overpredicts Q1 at 650M–15B: 0.41–0.44 predicted vs 0.32–0.35 observed.
- It underpredicts Q4 at 150M–650M: 0.43–0.44 vs 0.50–0.52.
- It shows no decline in any quartile, whereas the observed Q3 and Q4 curves decline after 650M.

**Verdict: inconclusive for gamma.** The shared-s form misses the quartile heights and the post-peak decline; the s-per-quartile form fits within the CIs at 22 of 24 points.

## 8. Deployment test (same 5 folds, one size per held-out assay)

| rule | mean held-out Spearman | 95% CI | mean params |
|---|---|---|---|
| (a) always 15B | 0.4256 | [0.4024, 0.4490] | 1.5e10 |
| (b) always 650M | 0.4388 | [0.4127, 0.4659] | 6.5e8 |
| (c) model c* (main fit) | 0.4256 | [0.4024, 0.4490] | 1.5e10 |
| (d) oracle | 0.4890 | [0.4649, 0.5129] | 5.2e9 |
| (c) − (b), paired | −0.0132 | [−0.0269, +0.0007] | |
| (b) − (a), paired | +0.0132 | [−0.0007, +0.0269] | |

- Rule (c) picked 15B for all 216 assays, so it is identical to rule (a). Picks per size, 8M→15B: 0 / 0 / 0 / 0 / 0 / 216.
- The oracle's picks, 8M→15B: 6 / 18 / 37 / 60 / 29 / 66.

**Verdict: does not support gamma > 0.** The fitted c* is above 15B for every assay, so rule (c) never picks a smaller model.

## Blockers

1. **q is not identified in the main and length fits.** The least-squares optimum has q → 0 (at the lower bound in 31–35% of draws). The CIs for k*, c* and q are therefore unbounded above or meaningless.
   - The functional form cannot produce both the steep rise from 8M to 650M and the small drop from 650M to 15B; the drop for all assays is 0.438 → 0.425.
   - Any q large enough to place the peak in range raises RMSE (see the profile table under task 1).
   - This is also why rule (c) in task 8 equals always-15B.
2. **Gamma is driven by the rising part of the curve.** With q ≈ 0, gamma > 0 means deeper MSAs reach the plateau at smaller c. It does not show a shift in a peak.
3. **Task 6 statistic is coarse.** It uses the discrete argmax over 6 sizes. Q1's peak sits at the largest size, which is the edge of the grid, so its true peak could lie beyond 15B. Any gamma > 0 shrinks the variance, mostly by moving Q1 toward the others.
4. **Bootstrap fits are warm-started from the full-data estimate, not multistarted.** All 6,000 fits converged (ftol, status 2).
5. **The CV paired-difference CI resamples held-out assays with the fold fits held fixed.**
6. **Spearman is treated as Gaussian.** Observed per-assay Spearman values include negatives; the model's range is [0, 1).
7. **Sequence length is entered only in task 4.** The earlier observation that the depth effect also correlates with length (Spearman 0.18) is untested in tasks 1–3.

## Files

- `results/theory_fit/`:
  - `fit_params.csv`
  - `bootstrap_draws_{main,sq,len}.csv`
  - `profile_over_ln_q.csv`
  - `cv_summary.csv`, `cv_heldout_predictions.csv`
  - `peaks_pred_vs_obs.csv`
  - `collapse_peak_x_variance.csv`
  - `quartile_curves_obs_vs_pred.csv`
  - `deployment_rules.csv`, `deployment_pick_counts.csv`, `deployment_per_assay.csv`
- `plots/theory_fit/`:
  - `collapse_gamma0_vs_fitted.png`
  - `fit_quality_quartile_curves.png`

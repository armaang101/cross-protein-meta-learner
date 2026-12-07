# Theory fit report v2: memorization term q·k^(2β) (IMLO brief v2)

Date: 2026-11-26. Script: `scripts/04_theory_fit_v2.py` (seed 0, B = 2,000 assay resamples, 18 worker processes, 13–17 min per run). Log: `results/theory_fit_v2/04_theory_fit_v2_log.txt`. I ran it twice and all 14 CSVs came out byte-identical. No v1 file was changed.

**Data.** 216 assays × 6 ESM-2 sizes (SPG1_STRSG_Olson_2014 dropped because N = 0). Quartiles Q1/Q2/Q3/Q4 have 55/53/55/53 assays.

**Fits.**
- Every fit uses 50 random starts. Bootstrap fits also get the full-data estimate as a 51st start.
- Bounds: β ∈ [0.01, 2], ln q ∈ [−60, 20], ln s ∈ [−20, 20], ln c0 ∈ [−10, 60], γ and δ ∈ [−5, 5].
- k* is found with brentq on ln k. The root matches a dense numeric argmax (self-check), and β = 1 reproduces (s/q)^(1/3).
- All CIs are 95% percentile intervals from the same 2,000 resamples.

## 1. Main fit

| param | estimate | 95% CI | at a bound |
|---|---|---|---|
| γ | **0.358** | [0.226, 0.704]; 0 draws ≤ 0 | — |
| β | **0.010 (lower bound)** | [0.010, 2.000]; 16.3% of draws ≥ 1 | 19.8% at 0.01, 13.0% at 2 |
| ln c0 | 17.64 (c0 = 4.6e7) | [17.00, 28.66] | — |
| ln q | −34.5 | [−54.9, 0.34] | 1.6% (below the 5% threshold) |
| ln s | 1.31 | [−20.0, 1.45] | 13.9% at −20 |
| RMSE | **0.1989** | [0.1852, 0.2101] | v1: 0.1989 |

- **Starts.** All 50 of 50 starts reached within 1% of the best loss, and 48 of 50 within 0.1%. Across bootstrap resamples the median was 50 (1%) and 48 (0.1%); 3.8% of resamples had fewer than 5 starts within 1%.
- **What the optimum means.** With β = 0.01, the memorization term q·k^0.02 ≈ e^−34.5 is effectively a small constant. So the fit switches memorization off again, this time through β instead of q.

**Verdict:**
- **β:** the CI does not exclude 1; it spans the whole allowed range.
- **RMSE:** identical to v1.
- **γ > 0:** supported.

## 2. Is c* inside [8M, 15B]? (quartile median N)

| quartile | median N | main fit: share of resamples with c* in range | s-per-quartile fit (task 4) |
|---|---|---|---|
| Q1 | 0.59 | 1.7% | 97.5% |
| Q2 | 16.0 | 4.5% | 99.4% |
| Q3 | 77.5 | 22.5% | 99.4% |
| Q4 | 298.7 | 30.4% | 99.5% |

**Verdict: does not for the main fit; supports for the s-per-quartile fit.**

## 3. Held-out comparison (5-fold CV over assays)

| model | held-out RMSE | 95% CI |
|---|---|---|
| free γ, free β | 0.2008 | [0.1877, 0.2131] |
| γ = 0 | 0.2057 | [0.1921, 0.2183] |
| β = 1 | 0.2008 | [0.1877, 0.2131] |
| free − (γ = 0) | **−0.0049** | [−0.0099, −0.00001]; free better on 62% of assays |
| free − (β = 1) | **+0.000006** | [+0.0000005, +0.000015]; largest prediction difference 0.006 |

- γ fitted in each fold: 0.358, 0.479, 0.330, 0.343, 0.319.
- β fitted in each fold: 0.44, 2.00, 0.12, 0.65, 0.07.

**Verdict:**
- **γ:** supports γ > 0. The CI upper end is −0.00001, which barely excludes 0.
- **β:** does not support freeing β. Free β is no better than β = 1 out of sample.

## 4. Variant: s per quartile, β free

| param | estimate | 95% CI |
|---|---|---|
| γ | **0.149** | [0.047, 0.250]; 0.3% of draws ≤ 0 |
| β | **0.394** | [0.023, 2.000]; 8.7% of draws ≥ 1 |
| ln q | −6.48 | [−30.3, 0.74] |
| s Q1 / Q2 / Q3 / Q4 | 6.91 / 4.16 / 2.90 / 2.56 | ln s Q1 [1.31, 2.28], Q4 [−19.3, 1.20] |
| RMSE | 0.1929 | [0.1778, 0.2043] |

- How often parameters sit at a bound: β 0.7% at 0.01 and 5.3% at 2; ln q 0.15%.
- Starts: median 48 of 50 within 1%.

**Verdict:**
- **γ > 0:** supported.
- **β:** inconclusive (CI includes 1).

## 5. Variant: length

| param | estimate | 95% CI |
|---|---|---|
| γ | **0.372** | [0.123, 0.610]; 0.05% of draws ≤ 0 |
| δ | −0.743 | [−1.311, 0.228]; 86% of draws ≤ 0 |
| β | 0.888 | [0.010, 2.000] |
| RMSE | 0.1986 | [0.1838, 0.2092] |

- ln s sits at its −20 bound in the full fit and in 52.7% of draws.
- Only a median of 4 of 50 starts reached within 0.1% of the best loss.

**Verdict:**
- **γ > 0:** supported.
- **δ:** inconclusive.
- **Fit stability:** poorly identified.

## 6. Predicted c* vs observed peak

| quartile | observed peak (bootstrap range) | main c* [CI] | nearest | % resamples nearest = observed | s-per-quartile c* [CI] | nearest | % resamples nearest = observed |
|---|---|---|---|---|---|---|---|
| Q1 | 15B (15B–15B) | 9e24 [2.9e10, 2e28] | 15B | 99.4% | 4.4e9 [1.9e9, 1.5e10] | 3B | 23.4% |
| Q2 | 650M (650M–15B) | 3e24 [1.2e10, 5e27] | 15B | 0.0% | 2.0e9 [9.3e8, 7.1e9] | 3B | 16.3% |
| Q3 | 650M (650M–3B) | 2e24 [5.9e9, 3e27] | 15B | 0.1% | 1.3e9 [4.4e8, 5.5e9] | 650M | 51.3% |
| Q4 | 650M (150M–650M) | 1e24 [2.8e9, 2e27] | 15B | 0.6% | 1.0e9 [3.5e8, 4.4e9] | 650M | 70.2% |

**Verdict:**
- **Main fit:** does not match; it puts every quartile at 15B.
- **s-per-quartile fit:** inconclusive. Its nearest size matches Q3 and Q4, and is one size step off for Q1 (too small) and Q2 (too large).

## 7. Collapse (`plots/theory_fit_v2/collapse_gamma0_vs_fitted_v2.png`)

| γ | peak x (Q1, Q2, Q3, Q4) | variance across quartiles | 95% CI |
|---|---|---|---|
| 0 | 10.18, 8.81, 8.81, 8.81 | 0.465 | [0.310, 0.711] |
| 0.358 (v2 fit) | 10.09, 9.24, 9.49, 9.70 | 0.130 | [0.025, 0.269] |
| difference | | **−0.335** | [−0.535, −0.146]; fitted lower in 98.7% of draws |

The overlaid v2 model curve (β = 0.01) plateaus; its peak, k*, lies far outside the plotted range. **Verdict: supports γ > 0** (same Q1 caveat as v1).

## 8. Fit quality (`plots/theory_fit_v2/fit_quality_quartile_curves_v2.png`)

| fit | quartile-mean points outside the observed 95% CI | RMSE vs the 24 quartile means |
|---|---|---|
| main | 7 / 24 | 0.050 |
| s per quartile | 2 / 24 | 0.021 |

**Verdict: inconclusive.** Both rows are the same as v1. The main fit still misses the quartile heights and the decline after 650M.

## 9. Deployment test (same 5 folds)

| rule | mean held-out Spearman [CI] | vs always-650M [CI] | mean params | picks 8M/35M/150M/650M/3B/15B |
|---|---|---|---|---|
| (a) always 15B | 0.4256 [0.4024, 0.4490] | −0.0132 [−0.0269, +0.0007] | 1.5e10 | 0/0/0/0/0/216 |
| (b) always 650M | 0.4388 [0.4127, 0.4659] | — | 6.5e8 | 0/0/0/216/0/0 |
| (c) v2 model c* | 0.4259 [0.4030, 0.4491] | −0.0129 [−0.0266, +0.0011] | 1.49e10 | 0/0/0/0/1/215 |
| (d) depth threshold | **0.4442** [0.4197, 0.4698] | +0.0054 [−0.0033, +0.0152] | 5.7e9 | 0/0/0/140/0/76 |
| (e) oracle | 0.4890 [0.4649, 0.5129] | +0.0501 [+0.0409, +0.0601] | 5.2e9 | 6/18/37/60/29/66 |

Rule (d) per fold, as Neff/L threshold and size pair:

| fold | threshold | shallow assays | deep assays |
|---|---|---|---|
| 0 | 25.7 | 15B | 650M |
| 1 | 25.4 | 15B | 650M |
| 2 | 2.43 | 15B | 650M |
| 3 | 1.72 | 15B | 650M |
| 4 | 25.4 | 15B | 650M |

**Verdict:**
- **(c), the model rule:** does not support; it is the same as always-15B for 215 of 216 assays.
- **(d), the empirical rule:** inconclusive. It picks shallow → 15B and deep → 650M in every fold, but its gain over always-650M has a CI that includes 0.

## v1 vs v2

| quantity | v1 (β = 1) | v2 (β free) |
|---|---|---|
| main RMSE | 0.1989 | 0.1989 |
| γ main | 0.358 [0.226, 0.566] | 0.358 [0.226, 0.704] |
| how memorization is switched off | ln q at bound in 31% of draws | β at a bound in 33% of draws; ln q at bound in 1.6% |
| main c* nearest size, Q1–Q4 | 15B / 15B / 15B / 15B | 15B / 15B / 15B / 15B |
| CV free − (γ = 0) | −0.0048 [−0.0098, +0.0001] | −0.0049 [−0.0099, −0.00001] |
| s-per-quartile γ | 0.144 [0.050, 0.255] | 0.149 [0.047, 0.250] |
| s-per-quartile c* nearest size, Q1–Q4 | 15B / 3B / 3B / 3B | 3B / 3B / 650M / 650M |
| model deployment rule | 0.4256 (always 15B) | 0.4259 (215 × 15B) |

## Blockers

1. **β is not identified, and memorization still switches off.** β's CI spans the whole bound range [0.01, 2]. β sits at a bound in 32.8% of resamples (over 5%). q is at a bound in only 1.6% of resamples (under 5%), but that does not mean a peak is identified:
   - With β → 0.01, q·k^(2β) is about constant and merges with s.
   - In 13.9% of draws s goes to its bound and q·k^(2β) takes over s's role.
   - The diagnosis in the brief, that memorization grows too steeply, is not rescued by a free β: with the shared s, the optimum is still no peak.
2. **The 1% starts criterion is loose** because the loss surface is flat; I also report 0.1%. The length variant has a median of only 4 of 50 starts within 0.1%.
3. **Optimizer stopping criteria.** 9 of the 2,000 main-fit bootstrap fits stopped on the step-size or both-criteria condition instead of the loss-change one. All other fits stopped on the loss-change condition.
4. **β varies a lot across CV folds** (0.07–2.0).
5. **The CV and deployment CIs resample held-out assays with the fold fits fixed.**
6. **Task 7 uses the discrete argmax over 6 sizes**, and Q1's observed peak is at the largest size, the edge of the grid.

## Files

- `results/theory_fit_v2/`:
  - `fit_params.csv`, `multistart_summary.csv`
  - `bootstrap_draws_{main,sq,len}.csv`
  - `peaks_pred_vs_obs.csv`
  - `cv_summary.csv`, `cv_heldout_predictions.csv`
  - `deployment_rules.csv`, `deployment_per_assay.csv`, `deployment_threshold_rule_per_fold.csv`
  - `collapse_peak_x_variance.csv`
  - `quartile_curves_obs_vs_pred.csv`, `fit_quality_summary.csv`
- `plots/theory_fit_v2/`:
  - `collapse_gamma0_vs_fitted_v2.png`
  - `fit_quality_quartile_curves_v2.png`

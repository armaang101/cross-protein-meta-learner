# Theory fit v3: noise falls with depth, s(N) = s0·N^−η

Setup:
- Data: 216 assays (SPG1_STRSG_Olson_2014 dropped, N = 0).
- Fits: 50 random starts per fit.
- Bootstrap: 2,000 assay resamples, seed 0. All 2,000 converged (lsq status 2).
- Reproducibility: run twice; all 12 CSVs in `results/theory_fit_v3/` were byte-identical (md5).
- Script: `scripts/05_theory_fit_v3.py`.

## 1. Main fit

| parameter | estimate | 95% CI |
|---|---|---|
| γ | 0.145 | [0.046, 0.241] |
| η | 0.146 | [0.087, 0.306] |
| ln c0 | 16.88 | [16.39, 17.42] |
| ln q | −8.63 | [−31.59, 0.39] |
| ln s0 | 1.80 | [1.44, 2.07] |
| β | 0.537 | [0.023, 2.00] |
| **RMSE** | **0.1933** | [0.1794, 0.2045] |

How stable the fit is:
- **Starts:** 46 of 50 starts land within 0.1% of the best loss (47 within 1%). In the bootstrap, the median is 44 starts within 0.1%.
- **Bounds:** 18.1% of resamples have some parameter at a bound. Almost all of these are β at its upper bound of 2 (16.6%); β is at its lower bound in 1.5%, and ln q in 0.05%.
- **RMSE vs earlier fits:** the v1 main fit was 0.1989 [0.185, 0.210], and the v2 per-quartile-noise fit was 0.1929 [0.1778, 0.2043].

**Verdict:** depth lowers noise (η > 0, CI excludes 0), and the peak stays switched on: β = 0.54, compared with 0.01 in v2. With 6 parameters, v3 gets the same RMSE as v2's 8-parameter per-quartile fit. β itself is poorly pinned down.

## 2. Peak in range (c* at each quartile's median N)

| quartile | median N | c* | 95% CI | share of resamples with c* in [8M, 15B] |
|---|---|---|---|---|
| Q1 | 0.59 | 4.93B | [2.19B, 18.9B] | 94.6% |
| Q2 | 16.0 | 2.43B | [0.98B, 9.27B] | 99.6% |
| Q3 | 77.5 | 1.73B | [0.64B, 6.71B] | 99.7% |
| Q4 | 298.7 | 1.29B | [0.44B, 5.17B] | 99.7% |

**Verdict:** yes, the peak is inside the tested range in 95–100% of resamples, and c* falls as depth rises. For comparison, the v2 main fit had the peak in range in only 2–30% of resamples.

## 3. Held-out comparison (5-fold CV over assays, v2 folds)

CI A resamples held-out assays with the fold fits held fixed. CI B refits all four models inside 1,000 bootstrap resamples of the folds.

| model or difference | held-out RMSE | CI A | CI B | share of assays v3 better (A) / share of resamples v3 better (B) |
|---|---|---|---|---|
| v3 | 0.1957 | [0.1825, 0.2083] | [0.1828, 0.2108] | |
| v3 with η = 0 | 0.2008 | [0.1877, 0.2131] | [0.1882, 0.2157] | |
| v3 with γ = 0 | 0.1965 | [0.1832, 0.2089] | [0.1833, 0.2109] | |
| v2 per-quartile noise | 0.1968 | [0.1828, 0.2102] | [0.1829, 0.2130] | |
| v3 − (η = 0) | **−0.0051** | [−0.0098, −0.0009] | [−0.0120, −0.0002] | 62% / 98% |
| v3 − (γ = 0) | −0.0008 | [−0.0018, +0.0002] | [−0.0020, +0.0007] | 57% / 78% |
| v3 − v2 per-quartile | −0.0011 | [−0.0038, +0.0018] | [−0.0064, +0.0033] | 46% / 74% |

The η = 0 model reproduces v2's main CV result exactly (0.2008), which checks that the CV code matches v2's.

**Verdict:**
- Letting noise depend on depth helps out of sample: both CIs exclude 0.
- With the depth term in, γ is no longer clearly needed: its difference CI includes 0.
- The smooth noise law matches the four free per-quartile noise levels; neither is better.

## 4. Predicted vs observed best size

| stratum | median N | c* | predicted size | observed best | observed-best bootstrap range | match? |
|---|---|---|---|---|---|---|
| Q1 | 0.59 | 4.93B | 3B | 15B | 3B–15B | no |
| Q2 | 16.0 | 2.43B | 3B | 650M | 650M–3B | no |
| Q3 | 77.5 | 1.73B | 3B | 650M | 650M–3B | no |
| Q4 | 298.7 | 1.29B | 650M | 650M | 150M–650M | yes |
| 8 bins, B1→B8 | 0.37→714 | 5.45B→1.07B | 3B ×7, then 650M | 15B, 15B, 650M, 3B, 650M, 650M, 650M, 650M | | 2/8 (B4, B8) |

The c* CIs for each of the 8 bins are in `peaks_pred_vs_obs.csv`.

**Verdict:** c* moves in the right direction, falling with depth, but it moves too little. It predicts 3B almost everywhere, so it misses 15B for shallow assays and 650M for the middle quartiles. 1/4 quartiles match and 2/8 bins match.

## 5. Deployment (held-out Spearman, v2 folds)

| scope | rule | mean | 95% CI | difference vs always-650M | 95% CI | mean params | picks (150M/650M/3B/15B) |
|---|---|---|---|---|---|---|---|
| all 216 | always 15B | 0.4256 | [0.4022, 0.4503] | −0.0132 | [−0.0264, +0.0011] | 15B | 0/0/0/216 |
| | always 650M | 0.4388 | [0.4122, 0.4641] | 0 | n/a | 650M | 0/216/0/0 |
| | **v3 c*** | 0.4399 | [0.4136, 0.4653] | +0.0011 | [−0.0080, +0.0113] | 3.3B | 1/48/152/15 |
| | v2 depth threshold | 0.4442 | [0.4186, 0.4694] | +0.0054 | [−0.0033, +0.0151] | 5.7B | 0/140/0/76 |
| | oracle | 0.4890 | [0.4641, 0.5125] | +0.0501 | [+0.0410, +0.0607] | 5.2B | 37/60/29/66 (plus 8M 6, 35M 18) |
| Q1 (55) | always 15B | 0.3545 | [0.3040, 0.4011] | **+0.0335** | [+0.0018, +0.0655] | 15B | 0/0/0/55 |
| | always 650M | 0.3210 | [0.2621, 0.3791] | 0 | n/a | 650M | 0/55/0/0 |
| | v3 c* | 0.3354 | [0.2793, 0.3882] | +0.0145 | [−0.0089, +0.0385] | 5.8B | 0/0/42/13 |
| | v2 depth threshold | 0.3487 | [0.2963, 0.3976] | +0.0277 | [−0.0018, +0.0589] | 14.7B | 0/1/0/54 |
| | oracle | 0.4030 | [0.3492, 0.4559] | +0.0820 | [+0.0608, +0.1059] | 8.0B | 5/9/5/28 (plus 8M 3, 35M 5) |

**Verdict:**
- **All assays:** the v3 rule is no better than always choosing 650M, and it is below the threshold rule.
- **Q1:** v3 picks 3B where 15B is better. It recovers less than half of the gain from always-15B, which is the only rule whose CI excludes 0.

## 6. Figure

The figure is `plots/theory_fit_v3/quartile_curves_obs_vs_v3.png`. I opened it and checked it against `quartile_curves_obs_vs_pred.csv` and the task 2 table:
- The c* markers sit at 1.29B for Q4, 1.73B for Q3, 2.43B for Q2, and 4.93B for Q1, all inside the plotted range.
- Fit to the 24 quartile-mean points: RMSE 0.023, with 2 of 24 predictions outside the observed CI (Q1 at 8M and Q2 at 35M).

## v1 / v2 / v3 comparison

| | v1 main | v2 main | v2 per-quartile noise | v3 |
|---|---|---|---|---|
| free parameters | 4 | 5 | 8 | 6 |
| RMSE [95% CI] | 0.1989 [0.185, 0.210] | 0.1989 [0.185, 0.210] | 0.1929 [0.178, 0.204] | 0.1933 [0.179, 0.205] |
| held-out RMSE [CI A] | 0.2008 [0.188, 0.213] | 0.2008 [0.188, 0.213] | 0.1968 [0.183, 0.210] (v3 run) | 0.1957 [0.183, 0.208] |
| memorization term | off (q → 0) | off (β → 0.01) | on (β 0.39) | on (β 0.54 [0.02, 2]) |
| c* in range, Q1 to Q4 | n/a (none in range) | 1.7% to 30% | 97.5% to 99.5% | 94.6% to 99.7% |
| deployment vs 650M | n/a | threshold +0.0054 [−0.003, +0.015] | n/a | c* +0.0011 [−0.008, +0.011] |

## Blockers

- **β:** weakly identified. Its CI is [0.02, 2]; it sits at the upper bound in 16.6% of resamples, and the per-fold β ranges from 0.05 to 1.70. Because of this, ln q's CI is wide too ([−31.6, 0.4]).
- **Refit-CV bootstrap:** it used 1,000 fold resamples rather than 2,000. The brief does not set a count for this CI, and 2,000 would have taken another ~38 minutes per run.
- **CIs for the comparison models' full fits:** the η = 0, γ = 0 and per-quartile full fits were not bootstrapped, so their in-sample RMSEs have no CIs. Their held-out RMSEs do (task 3).
- **v1 and v2 comparison values:** these were copied from the v1 and v2 CSVs, not recomputed.

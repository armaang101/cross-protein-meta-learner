# Calibrated performance predictor (ESM-2, ProteinGym)

**Setup**
- Data: 216 assays (MSA_Neff_L > 0) × 6 ESM-2 sizes.
- Cross-validation: the same 5 folds as v2/v3.
- Bootstrap: 2,000 assay resamples, seed 0.
- Script: `scripts/07_predictor.py`. It imports 05 unchanged, and asserts that its refitted full-data fits and CV predictions equal v3's CSVs.
- Reproducibility: run twice; all 13 CSVs in `results/predictor/` are byte-identical.

**Predictor**
- `predict_spearman(neff_l, n_params, …)` in 07. A ready-made grid of values is in `results/predictor/predictor_table.csv`.
- It returns the expected Spearman, a 95% CI on that expected value, and a 90% band for a single new assay.
- The band is the prediction plus the 5% and 95% quantiles of the training residuals, roughly −0.35 to +0.30.

**Models compared**
- **γ-free (primary, see task 6):** k = c/c0, s = s0·N^−η.
- **v3 (secondary):** the full six-parameter model.
- "γ-free − X" below is the paired difference in held-out MAE; negative means the γ-free model is better.

## 6. Primary model: γ fixed at 0 (reported first because it decides the primary)

**Parameters**

| model | η | c0 | q | s0 | β | γ | RMSE |
|---|---|---|---|---|---|---|---|
| γ-free | 0.179 [0.113, 0.333] | 12.6M [9.7M, 17.2M] | 0.050 [≈0, 1.25] | 6.45 [4.43, 8.78] | 0.18 [0.03, 2.00] | 0 (fixed) | 0.1940 [0.1802, 0.2054] |
| v3 | 0.146 [0.087, 0.306] | 21.4M [13.1M, 36.7M] | 0.0002 [≈0, 1.48] | 6.04 [4.22, 7.92] | 0.54 [0.02, 2.00] | 0.145 [0.046, 0.241] | 0.1933 [0.1794, 0.2045] |

**Fit stability**
- γ-free: 43 of 50 starts land within 0.1% of the best loss. 4.3% of resamples have a parameter at a bound, all of them β; one resample stopped on the step-size tolerance (status 3) instead of the loss tolerance.
- v3: 46 of 50 starts within 0.1%. 18.1% of resamples have a parameter at a bound.

**Peak size c\* at each quartile's median depth**

| quartile | γ-free c* [CI] | share of resamples with c* in [8M, 15B] | γ-free nearest size | v3 c* [CI] | v3 nearest size | observed best |
|---|---|---|---|---|---|---|
| Q1 | 1.73B [1.14B, 6.02B] | 99.95% | 3B | 4.93B [2.19B, 18.9B] | 3B | 15B |
| Q2 | 1.14B [0.67B, 5.44B] | 99.95% | 650M | 2.43B [0.98B, 9.27B] | 3B | 650M |
| Q3 | 0.93B [0.52B, 5.21B] | 99.95% | 650M | 1.73B [0.64B, 6.71B] | 3B | 650M |
| Q4 | 0.79B [0.42B, 5.04B] | 99.95% | 650M | 1.29B [0.44B, 5.17B] | 650M | 650M |

**Choosing the primary:** held-out MAE, γ-free − v3 = **+0.0008 [−0.0001, +0.0017]**. The CI includes 0, so under the brief's rule the γ-free model is primary.

**Verdict:**
- The γ-free model is not detectably worse on held-out MAE.
- Its predicted best size matches the observed best in 3 of 4 quartiles (v3: 1 of 4).
- Its weakness is task 3: it almost never predicts that 15B beats 650M.

## 1. Held-out calibration (1,296 assay × size pairs)

**Overall**

| model | Pearson r | Spearman ρ | MAE | 90% band coverage |
|---|---|---|---|---|
| **γ-free** | 0.461 [0.396, 0.527] | 0.462 [0.392, 0.533] | 0.157 [0.146, 0.169] | 89.0% [86.2, 91.7] |
| v3 | 0.468 [0.402, 0.535] | 0.468 [0.397, 0.539] | 0.157 [0.145, 0.169] | 89.3% [86.4, 91.9] |

**MAE by depth quartile and by size**

| model | Q1 | Q2 | Q3 | Q4 | 8M | 35M | 150M | 650M | 3B | 15B |
|---|---|---|---|---|---|---|---|---|---|---|
| γ-free | .189 [.167,.210] | .129 [.109,.149] | .163 [.135,.192] | .149 [.127,.172] | .158 [.141,.175] | .174 [.159,.191] | .165 [.150,.182] | .157 [.143,.172] | .148 [.133,.162] | .143 [.129,.157] |
| v3 | .186 [.165,.208] | .128 [.110,.149] | .162 [.135,.192] | .149 [.126,.173] | .157 [.141,.175] | .172 [.157,.189] | .166 [.150,.182] | .158 [.143,.172] | .146 [.131,.161] | .141 [.127,.155] |

**Verdict:**
- The 90% band is close to calibrated: 89% coverage, and 85–95% in every quartile and at every size (`calibration_breakdown.csv`).
- Error is largest for shallow assays (Q1).
- Predictions span 0.07–0.62 while actual values span −0.38–0.83, so the model explains only part of the per-assay spread (r ≈ 0.46).

## 2. Baselines (same folds and metrics)

| predictor | MAE | γ-free − X | v3 − X | Pearson r | coverage |
|---|---|---|---|---|---|
| global mean | 0.184 [0.172, 0.196] | −0.026 [−0.034, −0.019] | −0.027 [−0.035, −0.019] | −0.10 [−0.21, 0.01] | 89.7% |
| per-size mean | 0.166 [0.154, 0.179] | −0.009 [−0.015, −0.002] | −0.009 [−0.016, −0.003] | 0.37 [0.32, 0.42] | 89.4% |
| lookup (training quartile × size) | 0.158 [0.146, 0.171] | **−0.0003 [−0.0034, +0.0027]** | −0.0011 [−0.0040, +0.0016] | 0.45 [0.38, 0.52] | 88.9% |

The coverage CIs are in `calibration_metrics.csv`.

**Verdict:**
- Both models beat the global mean and the per-size mean.
- **The 24-cell lookup table matches the model.** The MAE difference is under 0.001 and its CI is centred on 0.
- For predicting per-assay Spearman, the fitted curve adds nothing over a table of training means.

## 3. Upgrade decision: is 15B better than 650M for this protein? (held-out)

| model | r (predicted vs actual gain) | accuracy | − always-no | says yes | mean actual gain when it says yes |
|---|---|---|---|---|---|
| **γ-free** | 0.16 [0.05, 0.26] | 54.2% [47.2, 61.1] | 0.0 [−1.9, +1.9] pts | 4 of 216 | +0.026 [−0.079, +0.182] |
| v3 | 0.15 [0.05, 0.26] | 57.9% [51.4, 64.4] | +3.7 [−4.2, +11.1] pts | 70 of 216 | +0.020 [−0.008, +0.048] |
| always no | n/a | 54.2% [47.7, 60.6] | 0 | 0 | n/a |
| always yes | n/a | 45.8% [39.4, 52.3] | −8.3 | 216 | −0.013 (mean gain over all assays) |

The truth is 15B better for 99 of the 216 assays.

**Verdict:**
- **Neither model makes this call reliably.** The γ-free model predicts a gain above 0 for only 4 assays, so it is effectively "always no".
- v3's accuracy is not distinguishable from "always no".
- The predicted gain is correlated with the actual gain, but weakly.

## 4. Saturation: share of the 216 assays with predicted peak c\* at or below each size (full-data fit)

| model | 8M–150M | 650M | 3B | 15B | 50B (extrapolated) | 100B (extrapolated) |
|---|---|---|---|---|---|---|
| **γ-free** | 0% [0, 0] | 2.3% [0, 60.2] | 100% [0, 100] | 100% [100, 100] | 100% [100, 100] | 100% [100, 100] |
| v3 | 0% [0, 0] | 0.9% [0, 39.8] | 68.5% [0, 97.7] | 100% [77.8, 100] | 100% [100, 100] | 100% [100, 100] |

**By taxon (share past peak at 650M / 3B)**

| taxon | γ-free | v3 |
|---|---|---|
| Human (96) | 1.0% [0, 53] / 100% [0, 100] | 1.0% [0, 36] / 60% [0, 96] |
| Prokaryote (49) | 4.1% [0, 88] / 100% [0, 100] | 0% [0, 60] / 92% [0, 100] |
| Eukaryote (40) | 2.5% [0, 55] / 100% [0, 100] | 0% [0, 39] / 65% [0, 100] |
| Virus (31) | 3.2% [0, 53] / 100% [0, 100] | 3.2% [0, 29] / 61% [0, 100] |

At 15B every taxon is at 100% under the γ-free model, and 100% (lower CI bound 70–95%) under v3.

**Verdict:**
- c* depends only weakly on depth, so the model places every assay's peak in one narrow band, roughly 0.4B–6B. The share past peak therefore jumps from about 0% to 100% between 650M and 3B.
- Where exactly the jump falls is uncertain, which is why the CIs at 650M and 3B are so wide.
- The model says the whole benchmark is past peak by 15B. The 50B and 100B values add nothing, since the share is already 100%; they are extrapolation.
- No taxon differs with a CI that excludes the others.

## 5. Shallow-protein rule (held-out)

The rule: use 15B if Neff_L is at or below the training fold's Q1 cutoff (1.8–3.7), otherwise use 650M.

| scope | rule | mean Spearman | − always-650M | mean params (× 650M) |
|---|---|---|---|---|
| Q1 (55 assays) | always 650M | 0.321 [0.265, 0.380] | 0 | 0.65B (1×) |
| | always 15B | 0.355 [0.304, 0.406] | **+0.034 [+0.003, +0.065]** | 15B (23×) |
| | shallow rule | 0.352 [0.302, 0.403] | +0.031 [+0.001, +0.061] | 14.5B (22×) |
| | γ-free model call | 0.323 [0.266, 0.381] | +0.002 [−0.004, +0.010] | 1.7B (2.6×) |
| | v3 model call | 0.355 [0.304, 0.406] | +0.034 [+0.003, +0.065] | 15B (23×) |
| Virus (31 assays) | always 15B | 0.336 [0.263, 0.408] | **+0.067 [+0.020, +0.118]** | 15B (23×) |
| | shallow rule | 0.320 [0.241, 0.401] | +0.052 [+0.016, +0.093] | 6.2B (9.5×) |
| | γ-free model call | 0.269 [0.189, 0.353] | 0 (never picks 15B) | 0.65B (1×) |
| | v3 model call | 0.321 [0.241, 0.402] | +0.052 [+0.016, +0.093] | 6.7B (10×) |
| All 216 assays | shallow rule | 0.446 [0.421, 0.472] | +0.007 [−0.001, +0.016] | 4.3B (6.6×) |

Always-650M for viral assays scores 0.269 [0.189, 0.353]. All rows are in `shallow_rule.csv`.

**Verdict:**
- The rule holds up on held-out data: within Q1, 15B beats 650M by about +0.03 Spearman, and for viral assays by +0.05 to +0.07.
- The cost is 23× the parameters on those assays, or 6.6× on average across the benchmark.
- The γ-free model's own call does not reproduce the rule. v3's call does (it picks 15B for all 55 Q1 assays).

## Blockers

- **The primary model can't make the upgrade call.** Under the brief's rule the γ-free model is primary (its MAE is not worse beyond the CI). But it never recommends 15B, while the six-parameter v3 is the only model that reproduces the shallow-protein rule. For per-assay Spearman prediction alone, the two models are interchangeable.
- **The lookup table matches the model** on every calibration metric (task 2).
- **β is weakly identified** in both models: its CI runs up to the upper bound of 2. q's CI runs down to about 0.
- **The 90% band is not adaptive.** It is one residual quantile pair per fold, the same for every depth and size. Coverage is 85–95% across groups, but the band is wide: about 0.65 Spearman units.
- **Saturation CIs come from refitting on each bootstrap resample** and measuring the share over that resample's assays. The 50B and 100B values are extrapolation beyond the fitted range.

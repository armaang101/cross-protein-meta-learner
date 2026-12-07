# Cross-family scaling law: results

- **G1 FAIL.** ESM-2 best (650M) minus largest (15B) = +0.0130 [-0.0013, 0.0274] (217 assays): the CI includes 0. No other family declines significantly. **No family shows a significant pooled decline.**
- **G2 FAIL.** On held-out assays the shared law (a) does not beat the q = 0 model (c): a - c = +0.000011 [-0.000001, 0.000025]. It does not beat log-linear (d) either: a - d = -0.00033 [-0.00090, 0.00021]. It is worse than per-family fits (b): a - b = +0.00080 [0.00056, 0.00106]. **(c) is as good as (a): no evidence for a peak mechanism. Per the brief, the decline story is about ESM-2 alone.**
- **G3 PASS.** Pooled leave-one-family-out RMSE, law minus log-linear = -0.0885 [-0.1222, -0.0169]. Direction is correct in 5/6 families for both methods; both miss ESM-2's decline. The win comes from saturation versus unbounded linear extrapolation, not from a peak, because q sits at its lower bound.

Seed 0, CPU, 2,000 assay-level bootstrap resamples for every CI. **Reproducibility:** the full pipeline (scripts 20 -> 21 -> 22) ran twice from scratch, in the project folder and in a separate copy. All 17 CSVs and `param_counts_raw.json` are byte-identical (md5).

## Task 0: non-embedding parameter counts (`results/crossfam/param_counts.csv`)

Excluded from the counts: token and position embeddings (including ESM-2's unused absolute-position tensor and ProGen3's sequence-id embedding), output vocabulary projection and bias, buffers, and the ESM contact head. Counts were read from the HF safetensors header, or from the pytorch `.bin` zip header via a restricted unpickler, of the repos listed per row in the CSV. CARP counts are analytic.

| Family | Checkpoints: non-embedding params |
|---|---|
| ESM-2 | 8M 7,501,760; 35M 33,485,280; 150M 148,118,400; 650M 651,000,320; 3B 2,838,919,680; 15B 15,128,929,280 |
| ProGen2 | S 151,083,008; **M 764,705,280; Base 764,705,280**; L 2,517,160,960; XL 6,443,376,640 |
| ProGen3 (total / active) | 112m 112.1M / 32.5M; 219m 219.2M / 63.5M; 339m 338.8M / 98.1M; 762m 762.2M / 220.7M; 1B 1,354.9M / 392.3M; 3B 2,988.8M / 865.4M (8 experts, top-2) |
| RITA | S 85,056,000; M 302,311,424; L 679,959,552; XL 1,208,602,624 |
| CARP (analytic) | 600K 602,368; 38M 37,849,088; 76M 75,696,128; 640M 642,900,480 |
| Tranception-noR | S 85,082,112; M 302,337,024; L 708,397,056 |

**ProGen2 M vs Base.** Their checkpoint tensors are identical in shape and count (764,705,280). The ProGen2 paper gives both as 27 layers, 16 heads, head dim 96. They differ only in training: context 1024 vs 2048, learning rate, warm-up, gradient clipping, and 350k vs 400k steps. They are **treated as a replicate pair at the same c**: both enter every fit, and Task 1 reports S->M, S->Base, M->Base, M->L and Base->L. ProGen3 uses total parameters as primary.

**+/-20% sensitivity.** Uniform x0.8 and x1.2 scaling, and ProGen3-active counts, leave q, beta, s and RMSE unchanged; the shift is absorbed by c0_f. Over 500 random independent +/-20% draws per checkpoint: RMSE 0.0158 [0.0145, 0.0172], q at its lower bound in 97.4% of draws, and a finite c* in 1.0% (all of those above 10^16).

## Task 1: adjacent steps, best vs largest (217 assays)

| Family | Adjacent steps, mean paired diff [95% CI] | Best (mean [CI]) | Best - largest [CI] (best fixed) | CI with best re-selected per resample | Verdict |
|---|---|---|---|---|---|
| ESM-2 | 8->35M +0.113 [0.093, 0.135]; ->150M +0.082 [0.065, 0.100]; ->650M +0.038 [0.025, 0.050]; ->3B -0.006 [-0.016, 0.005]; ->15B -0.007 [-0.015, 0.002] | 650M 0.4382 [0.4117, 0.4656] | +0.0130 [-0.0013, 0.0274] | [0.0008, 0.0274] | FLAT |
| ProGen2 | S->M +0.048 [0.035, 0.061]; S->Base +0.045 [0.029, 0.060]; M->Base -0.003 [-0.013, 0.006]; M->L +0.000 [-0.008, 0.009]; Base->L +0.003 [-0.007, 0.015]; L->XL +0.013 [-0.001, 0.028] | XL 0.4056 [0.3855, 0.4267] | 0 (best = largest) | [0, 0.0044] | FLAT |
| ProGen3 | +0.045 [0.034, 0.057]; +0.031 [0.021, 0.042]; +0.026 [0.015, 0.038]; +0.027 [0.017, 0.038]; 1B->3B +0.008 [0.000, 0.016] | 3B 0.4106 [0.3908, 0.4321] | 0 | [0, 0] | RISING |
| RITA | S->M +0.052 [0.037, 0.067]; M->L +0.015 [0.005, 0.025]; L->XL +0.007 [-0.000, 0.015] | XL 0.3837 [0.3630, 0.4059] | 0 | [0, 0.0002] | FLAT |
| CARP | +0.178 [0.155, 0.204]; +0.056 [0.044, 0.069]; 76M->640M +0.063 [0.045, 0.081] | 640M 0.3895 [0.3660, 0.4132] | 0 | [0, 0] | RISING |
| Tranception-noR | S->M +0.055 [0.042, 0.068]; M->L +0.029 [0.015, 0.045] | L 0.3853 [0.3636, 0.4074] | 0 | [0, 0] | RISING |

**Verdict rule.** DECLINES if best != largest and the best - largest CI > 0. Otherwise RISING if the last-step CI > 0. Otherwise FLAT. The fixed-best CI is primary. The re-selected CI is biased upward by selecting the maximum in each resample. **Single best model across all six families:** ESM-2 650M, 0.4382 [0.4117, 0.4656].

## Task 2: ProGen2 on narrow-landscape proxies (217 assays split)

| Definition | Subset (n) | S | M | Base (764M) | L | XL | Best | Base - XL [CI] |
|---|---|---|---|---|---|---|---|---|
| N1: singles-only (no multi-mutants) | narrow (148) | 0.343 | 0.391 | **0.393** | 0.387 | 0.385 | Base | +0.0089 [-0.0098, 0.0270] |
| | complement (69) | 0.348 | 0.393 | 0.379 | 0.404 | **0.451** | XL | -0.0716 [-0.1151, -0.0317] |
| N2: few mutated positions (n_single/19 <= median) | narrow (109) | 0.324 | 0.368 | 0.367 | 0.378 | **0.414** | XL | -0.0468 [-0.0805, -0.0168] |
| | complement (108) | 0.365 | **0.416** | 0.411 | 0.407 | 0.397 | M | +0.0136 [-0.0052, 0.0325] |
| N1 and N2 | narrow (45) | 0.302 | 0.351 | 0.368 | 0.353 | **0.370** | XL | -0.0026 [-0.0424, 0.0396] |
| all | 217 | 0.344 | 0.392 | 0.389 | 0.392 | **0.406** | XL | -0.0167 [-0.0358, 0.0005] |

Per-checkpoint CIs are in the CSV; they are about +/-0.025 for the narrow subsets. Interaction, (Base - XL) narrow minus (Base - XL) complement: N1 +0.0805 [0.0368, 0.1276]; N2 -0.0604 [-0.0974, -0.0257]; N1 and N2 +0.0179 [-0.0270, 0.0624].

**Reading.** Under N1, the edit-distance-1 proxy closest to the paper's narrow-landscape description, Base is best, and Base - XL differs significantly between subsets. But Base is not significantly above XL within the narrow subset. Under N2 the pattern reverses. The published 764M peak is **subset-specific and definition-dependent**. It is not reproduced as a significant within-subset decline.

## Task 3: shared law fit (217 assays; per-checkpoint means, 28 points)

**Primary fit** has 14 parameters: shared lq, beta, ls; per family c0_f and A_f, with the geometric mean of A_f = 1 (see Blockers). It used 50 random starts; 7 converged within 0.1% of the best.

**Estimates.** log10 q = -12 (at the lower bound) [-12, 0.65]; beta = 1.77 [~0, 1.87]; log10 s = 0.695 [-0.63, 0.74]. log10 c0_f: ESM-2 7.02 [6.92, 7.14]; ProGen2 7.48 [7.30, 7.62]; ProGen3 7.86 [7.74, 7.97]; RITA 7.40 [7.26, 7.52]; CARP 6.34 [6.18, 7.37]; Tranception 7.50 [7.37, 7.62]. A_f: 1.094, 1.022, 1.052, 0.987, 0.860, 1.002.

**Fit quality.** RMSE 0.0156 [0.0123, 0.0181]. 89.5% of resamples have at least one parameter at a bound (lq at its lower bound in 74.3%). 13.6% of resamples show a peak.

**Held-out comparison (5-fold CV over assays, refit per fold, cold starts):**

| Model | Params | Held-out per-assay RMSE [CI] | Fold-mean-curve RMSE | Paired diff vs (a) [CI] (negative = a better) |
|---|---|---|---|---|
| (a) shared law | 14 | 0.18823 [0.17722, 0.19901] | 0.0503 | |
| (b) per-family fits | 30 | 0.18743 [0.17641, 0.19823] | 0.0472 | a - b +0.00080 [0.00056, 0.00106] |
| (c) q = 0 | 12 | 0.18822 [0.17721, 0.19900] | 0.0503 | a - c +0.000011 [-0.000001, 0.000025] |
| (d) log-linear | 12 | 0.18857 [0.17751, 0.19929] | 0.0515 | a - d -0.00033 [-0.00090, 0.00021] |
| (e) constant | 6 | 0.19777 [0.18656, 0.20799] | 0.0788 | a - e -0.00954 [-0.01171, -0.00741] |
| (a') no A_f | 9 | 0.18813 | 0.0499 | a - a' +0.00011 [-0.00026, 0.00047] |

## Task 4: leave one family out (217 assays)

Shared parameters are fit on 5 families. The held-out family's c0 is fit on its 2 smallest checkpoints, with A = 1. Log-linear is fit on the same 2 points.

| Held-out family | n predicted | Law RMSE [CI] | Log-linear RMSE [CI] | Direction at largest: law / log-linear |
|---|---|---|---|---|
| ESM-2 | 4 | 0.0434 [0.0224, 0.1859] | 0.2171 [0.1550, 0.2816] | wrong / wrong (actual decline) |
| ProGen2 | 3 | 0.0094 [0.0031, 0.0170] | 0.0346 [0.0206, 0.0487] | ok / ok |
| ProGen3 | 4 | 0.0193 [0.0080, 0.0261] | 0.0477 [0.0205, 0.0799] | ok / ok |
| RITA | 2 | 0.0046 [0.0011, 0.0233] | 0.0279 [0.0107, 0.0445] | ok / ok |
| CARP | 2 | 0.0067 [0.0015, 0.0205] | 0.0187 [0.0136, 0.0335] | ok / ok |
| Tranception-noR | 1 | 0.0058 [0.0003, 0.0179] | 0.0077 [0.0004, 0.0238] | ok / ok |
| **Pooled (16 points)** | 16 | **0.0243 [0.0147, 0.0935]** | **0.1128 [0.0837, 0.1454]** | **5/6 / 5/6** |

Law - log-linear = -0.0885 [-0.1222, -0.0169]; the law is better in 99.1% of resamples. A variant that also fits A_h on the 2 points gives 0.0426 [0.0321, 0.0830].

**Leakage check.** Each fold's shared fit uses only the 5 training families. Only the 2 smallest held-out checkpoints touch the c0 fit. Bootstrap warm starts come from the training-only fit. CV fits in Task 3 and Task 6 use cold starts with no full-data warm start (this was changed from a first run; the numbers were unchanged to 4 decimals).

## Task 5: predicted peaks (full shared fit, 217 assays)

| Family | Objective | Architecture | Corpus | log10 c0 [CI] | c0 rank | Trained range | c* (bootstrap) | Resamples with peak inside range |
|---|---|---|---|---|---|---|---|---|
| CARP | masked | dilated CNN | UniRef50 | 6.34 [6.18, 7.37] | 1 | 6.0e5-6.4e8 | none; CI lower bound 10^9.66 (**EXTRAPOLATION**) | 0% |
| ESM-2 | masked | transformer | UniRef50/UR50D | 7.02 [6.92, 7.14] | 2 | 7.5e6-1.5e10 | none; lower bound 10^9.47 (**EXTRAPOLATION**) | 6.6% |
| RITA | AR | transformer | UniRef100 | 7.40 [7.26, 7.52] | 3 | 8.5e7-1.2e9 | none; lower bound 10^9.83 (**EXTRAPOLATION**) | 0% |
| ProGen2 | AR | transformer | UniRef90 + BFD30 | 7.48 [7.30, 7.62] | 4 | 1.5e8-6.4e9 | none; lower bound 10^9.86 (**EXTRAPOLATION**) | 1.8% |
| Tranception-noR | AR | transformer + conv heads | UniRef100 | 7.50 [7.37, 7.62] | 5 | 8.5e7-7.1e8 | none; lower bound 10^9.91 (**EXTRAPOLATION**) | 0% |
| ProGen3 | AR (+GLM infill) | sparse MoE | PPA-1 | 7.86 [7.74, 7.97] | 6 | 1.1e8-3.0e9 | none; lower bound 10^10.30 (**EXTRAPOLATION**) | 0% |

**Peak location.** In the full fit q is at its bound, so c* is reported as infinite (no peak). 86.5% of resamples have no peak. Every family's peak is therefore **beyond its largest checkpoint: extrapolation**. Caveat: the bound-limited point-estimate curve does have a numerical maximum at log10 k = 2.74, which is c = 5.8e9 for ESM-2, inside its range. The curve drops only 0.0046 from there to 15B. That maximum is set by the q bound (Blockers).

**c0 ordering (rank-level only; no regression with n = 6).** The two masked families have the smallest c0, and the CNN has the smallest of all. The four autoregressive families are larger, and sparse ProGen3 is largest.

## Task 6: depth consistency (216 assays, MSA_Neff_L > 0; Neff_L quartiles)

| Quantity | Value [CI] |
|---|---|
| s by quartile Q1..Q4 (median Neff_L 0.59 / 16 / 77.5 / 299; n = 55/53/55/53) | 8.22 [3.12, 10.94]; 5.74 [1.53, 6.98]; 3.30 [0.00, 3.99]; 4.04 [0.00, 5.00] |
| s strictly decreasing? | No (Q4 > Q3); monotone in 10.6% of resamples |
| eta (ln s_Q on ln median N) | 0.135 [0.082, 1.422] |
| In-sample RMSE: restricted (s only, 18 params) / full (60) / none (15) | 0.0277 [0.0251, 0.0364] / 0.0153 [0.0136, 0.0188] / 0.0595 [0.0465, 0.0779]; restricted - full +0.0123 [0.0088, 0.0206] |
| CV held-out per-assay RMSE: restricted / full / none | 0.1810 / 0.1805 / 0.1865; r - f +0.0005 [-0.0004, 0.0015]; r - n -0.0054 [-0.0110, -0.0000] |

**Per-family s_Q.** Each family gets its own c0 and s_Q, with q, beta and A_f fixed.

| Family | s_Q (Q1..Q4) | eta [CI] | Monotone | Share of resamples monotone |
|---|---|---|---|---|
| ESM-2 | 9.77, 5.55, 3.78, 3.24 | 0.183 [0.119, 1.535] | yes | 76.6% |
| ProGen2 | 7.65, 5.70, 3.21, 4.38 | 0.115 [0.062, 0.906] | no | 3.3% |
| ProGen3 | 8.03, 5.63, 3.16, 4.38 | 0.124 [0.071, 0.893] | no | 1.5% |
| RITA | 6.68, 5.75, 3.24, 4.67 | 0.084 [0.027, 0.798] | no | 2.4% |
| CARP | 11.4, 6.30, 2.98, 3.54 | 0.213 [0.133, 1.998] | no | 17.8% |
| Tranception-noR | 6.90, 6.00, 3.18, 4.51 | 0.096 [0.040, 0.837] | no | 2.0% |

**Reading.**
- In-sample, the restricted model fits worse than letting everything vary. On held-out assays the two cannot be told apart.
- s falls from Q1 to Q3 in every family, and eta > 0 with CI excluding 0 in all six. This is consistent with the earlier ESM-2 eta ~ 0.146.
- s is strictly monotone only in ESM-2. In the other five, Q4 > Q3.

## Blockers and deviations

1. **A_f normalization.** With A_f fully free, A_f is degenerate with s (A runs to its bound). The primary model therefore constrains the geometric mean of A_f to 1. The fully free variant is reported in the CV table as a_freeA: 15 params, 0.18821.
2. **q at its lower bound (log10 q = -12).** Peaks are not identifiable. The convention is that q at the bound means no peak (c* = infinity), applied identically to the full fit and to the resamples. The point-estimate curve still has a maximum, inside ESM-2's range (Task 5).
3. **Bootstrap refits** use a warm start from the full-data optimum plus 20 random starts, not 50. The full-data and CV fits use 50+ starts.
4. **Counts not verified against papers.**
   - CARP counts are analytic from the ByteNet code with assumed hyperparameters (d_model, layers, slim). CARP Table S1 could not be retrieved.
   - The paper sizes for ProGen3 219m and 762m were not found in the text.
   - ProGen3 is fit on total parameters (active-parameter variant in the sensitivity check).
5. **Corpora** for RITA, Tranception and ESM-2 were not re-verified against the papers this session. ProGen2's own §4.3 peak claim was not verified from the paper text; Task 2 tests the brief's statement of it.
6. **Narrow proxies** are approximations. N1 = no multi-mutant variants; N2 = mutated positions <= median. Neither is the paper's exact landscape set.
7. **G2 "not meaningfully worse than (b)".** Not formally defined in the brief. It was coded as a - b CI lower bound <= 0. G2 fails on (c) and (d) regardless.
8. **CV leakage fix.** CV warm starts from the full-data fit were removed after a first run. The rerun numbers matched to 4 decimals.
9. **Script 20 needs network access** (HF header range requests). Counts were identical across both runs.
10. **Assay counts.** 216 assays are used for Task 6 only. All other tables use 217.

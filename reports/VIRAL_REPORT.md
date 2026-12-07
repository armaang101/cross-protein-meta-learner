# Is "viral" just "shallow"? (ESM-2, 15B vs 650M)

**Setup**
- Outcome: the per-assay gain g = ρ(15B) − ρ(650M), over 216 assays, 31 of them viral.
- Bootstrap: 2,000 assay resamples, seed 0. Cross-validation uses the v2 folds.
- Script: `scripts/08_viral.py`.
- Reproducibility: run twice; all 8 CSVs in `results/viral/` are byte-identical.

## 1. Decomposition: regression of g on depth, viral status and length (OLS, bootstrap CIs)

| model | log10 Neff_L | viral | log10 seq_len | R² |
|---|---|---|---|---|
| viral only | n/a | +0.094 [+0.045, +0.149] | n/a | 0.093 |
| + depth | −0.020 [−0.033, −0.009] | **+0.092 [+0.045, +0.145]** | n/a | 0.138 |
| + depth + length | −0.023 [−0.039, −0.007] | +0.095 [+0.045, +0.151] | −0.010 [−0.049, +0.025] | 0.139 |

**Verdict:** depth does not absorb the viral effect.
- Shallower assays do gain more from 15B: about +0.02 per 10× drop in Neff_L.
- On top of that, being viral adds about +0.09, and this barely changes when depth and length are added.
- Viral assays are not especially shallow: their median Neff_L is 16, against 18 for human assays.

## 2. Matched comparison

| group | n | Neff_L range (median) | mean g |
|---|---|---|---|
| viral | 31 | 0.26 to 9,091 (16.0) | +0.067 [+0.022, +0.121] |
| non-viral with Neff_L inside the viral range | 176 | 0.26 to 5,216 (41.3) | −0.029 [−0.043, −0.015] |
| same 176, reweighted to the viral depth quartiles | 176 | matches viral | −0.023 [−0.037, −0.010] |
| **viral − range-matched** | | | **+0.097 [+0.050, +0.150]** |
| viral − reweighted | | | +0.091 [+0.043, +0.146] |

**Verdict:** at comparable depth, viral assays gain about +0.09 to +0.10 from 15B, while non-viral assays lose about 0.03.
- The range match the brief asks for barely filters anything: the viral range covers 176 of the 185 non-viral assays.
- So I added a reweighted match, where each viral depth quartile counts equally. It gives the same answer.

## 3. Where to switch: 15B if Neff_L < threshold, otherwise 650M (all 216 assays, in-sample)

| rule | threshold [95% CI] | assays on 15B | mean ρ | vs always-650M | vs always-15B | mean params |
|---|---|---|---|---|---|---|
| **optimum** | **25.4 [1.63, 56.6]** | 94 | 0.448 [0.424, 0.473] | +0.009 [−0.001, +0.020] | +0.022 [+0.013, +0.032] | 6.9B |
| Q1 boundary (Neff_L ≤ 2.15) | 2.43 | 55 | 0.447 [0.423, 0.472] | +0.009 [+0.001, +0.018] | +0.022 [+0.010, +0.033] | 4.3B |
| always 650M | n/a | 0 | 0.439 [0.413, 0.466] | 0 | +0.013 [−0.001, +0.027] | 0.65B |
| always 15B | n/a | 216 | 0.426 [0.402, 0.449] | −0.013 [−0.027, +0.001] | 0 | 15B |

The full scan is in `threshold_scan.csv`. The median bootstrap threshold is 16.0, and 25% of bootstrap thresholds fall at or below the Q1 edge.

**Verdict:** the curve is a flat plateau from about 2 to 60, with two near-equal peaks at 2.4 and 25.
- The best threshold is poorly determined: its CI spans 1.6 to 57.
- The Q1 boundary nearly matches the in-sample optimum (mean ρ 0.4474 vs 0.4477; gain over 650M +0.0085 vs +0.0089, so 96% of it) using 38% fewer parameters per protein (4.3B vs 6.9B).

## 4. Held-out threshold (chosen on the training folds, applied to the held-out fold)

| | mean ρ | vs always-650M | vs always-15B | assays on 15B | mean params |
|---|---|---|---|---|---|
| held-out rule | 0.444 [0.420, 0.470] | +0.005 [−0.003, +0.015] | **+0.019 [+0.008, +0.029]** | 76 | 5.7B |

Thresholds chosen per fold: 25.7, 25.4, 2.43, 1.72, 25.4. These are identical to v2's depth-threshold rule.

**Verdict:**
- Out of sample, the depth switch clearly beats always-15B.
- Its gain over always-650M (+0.005) has a CI that includes 0.
- The chosen threshold jumps between the two peaks from fold to fold, which matches the flat curve in task 3.

## 5. How far right do the curves peak? Mean ρ by size

| group | 8M | 35M | 150M | 650M | 3B | 15B | 3B → 15B step | 15B best in |
|---|---|---|---|---|---|---|---|---|
| Virus (31) | .090 [.034,.155] | .118 [.053,.192] | .156 [.087,.233] | .269 [.190,.349] | .300 [.219,.374] | .336 [.263,.408] | **+0.037 [+0.013, +0.062]** | 99.8% of resamples |
| Q1 (55) | .150 [.100,.200] | .191 [.133,.245] | .288 [.230,.347] | .321 [.263,.379] | .335 [.282,.389] | .355 [.305,.403] | +0.019 [+0.002, +0.038] | 97.4% |
| all (216) | .205 [.178,.232] | .319 [.289,.350] | .401 [.373,.429] | .439 [.414,.465] | .433 [.409,.458] | .426 [.403,.448] | −0.007 [−0.017, +0.001] | 1.5% |

The 12 assays that are both viral and Q1 gain the most: +0.073 [+0.032, +0.125] from 3B to 15B (`size_curves_viral_Q1.csv`).

**Verdict:** both the viral curve and the Q1 curve are still rising at 15B, and their 3B → 15B step CIs exclude 0. The viral step is about twice the Q1 step.

**Inference (not a measurement):** since neither curve has flattened by 15B, a model larger than 15B would likely help viral and shallow proteins further. Nothing in this data measures how much.

## Blockers

- **The viral effect is not explained here.** I tested depth and sequence length only. Other plausible confounders were not tested: selection type, assay type, and how much viral sequence was in ESM-2's training data. There are only 31 viral assays.
- **The task 3 optimum is in-sample** and its CI is wide; task 4 is the honest estimate. The CIs on mean ρ in task 3 are for the level; the paired differences are tighter.
- **The task 2 range match** adds almost nothing as specified, because the viral depth range covers nearly all non-viral assays. The reweighted row is my addition.

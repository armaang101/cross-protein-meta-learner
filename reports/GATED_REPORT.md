# Depth-gated and cross-family blends (held-out, 216 assays)

**Setup**
- Folds: the same five v2 folds as `11_contrast.py`, with loading and z-scoring code copied from it.
- Every threshold t, weight and model choice is picked on the four training folds only.
- Bootstrap: 2,000 assay resamples, seed 0, folds held fixed.
- Compute measure: "Params" is the mean, over held-out assays, of the summed parameter counts of the models a rule runs on that assay (billions).
- Script: `scripts/12_gated.py`.
- Reproducibility: two runs gave byte-identical CSVs (all 11 in `results/gated/`). Later runs, made only to redraw the figure labels, matched too.
- Checks (asserted):
  - Each model's Spearman matches the per-assay CSV.
  - The always-blend baseline reproduces 11's (g) exactly (0.4572).
  - The gate's training-score matrix matches a direct per-assay loop.
  - T1 and T3 match a recomputation from raw scores for 5 assays.

## 1–2. Gated 650M/15B blend (blend if gated, else 650M)

| rule | mean ρ [CI] | vs 650M [CI] | vs always-blend [CI] | params [CI] |
|---|---|---|---|---|
| always-blend (w on training folds: 0.55–0.60 on 650M) | 0.457 [0.433, 0.482] | +0.018 [+0.012, +0.025] | n/a | 15.65 |
| T1: gate = Neff/L < t | 0.457 [0.432, 0.482] | +0.018 [+0.011, +0.025] | −0.0005 [−0.003, +0.002] | 11.97 [11.07, 12.80] |
| T2: gate = viral OR Neff/L < t | 0.457 [0.432, 0.482] | +0.018 [+0.011, +0.026] | −0.0004 [−0.003, +0.002] | 12.11 [11.28, 12.94] |

**Fold choices**
- T1: t = 105, 126, 126, 126, ∞; w(650M) = 0.45–0.55. Fold 4 picks "always blend".
- T2: t = 105, 105, 95, 105, ∞; same w.
- T2 − T1 = +0.0001 [−0.0008, +0.0010].

**Verdict:**
- Gating keeps the blend's accuracy for 24% less compute: about 3.7B fewer parameters per protein.
- It adds no accuracy: deep assays gain nothing from 15B, but lose nothing either.
- The viral flag adds nothing beyond depth.

## 3. Cross-family blend

| rule | mean ρ [CI] | vs 650M [CI] | vs 650M+15B blend [CI] | params |
|---|---|---|---|---|
| z(650M) + w·z(ProGen2 M) | 0.463 [0.441, 0.485] | **+0.024 [+0.014, +0.034]** | +0.006 [−0.003, +0.014] | 7.05 |
| z(650M) + w1·z(15B) + w2·z(ProGen2 M) | **0.471 [0.449, 0.493]** | **+0.032 [+0.022, +0.043]** | **+0.013 [+0.007, +0.020]** | 22.05 |

**Fold choices**
- Two-way: M = xlarge in every fold, w = 0.70–0.85.
- Three-way: M = xlarge in every fold, w1 = 0.6–0.7, w2 = 0.7–0.9. The three-way grid uses step 0.1, against 0.05 for the two-way.

**Verdict:**
- 650M + ProGen2-xlarge beats 650M at 7.05B parameters, less than half the 650M+15B blend's cost, and is at least as accurate as that blend.
- Adding 15B on top gives the best rule here, beating the 650M+15B blend by +0.013.

## 4. Residual correlation (partial Spearman given DMS, median over assays)

Each model's ranks were regressed on DMS ranks, and the residuals were correlated.

| pair | median residual corr [CI] | within-family (650M–15B) minus this [CI] | share of assays below 650M–15B [CI] |
|---|---|---|---|
| 650M–15B (within family) | **0.777 [0.759, 0.797]** | n/a | n/a |
| 650M–ProGen2 small | 0.642 [0.622, 0.674] | +0.113 [+0.099, +0.132] | 81% [76, 86] |
| 650M–medium | 0.677 [0.665, 0.697] | +0.092 [+0.077, +0.103] | 78% [72, 83] |
| 650M–base | 0.664 [0.639, 0.681] | +0.102 [+0.087, +0.122] | 81% [76, 87] |
| 650M–large | 0.659 [0.642, 0.681] | +0.094 [+0.079, +0.113] | 84% [79, 88] |
| 650M–xlarge | **0.614 [0.583, 0.650]** | +0.147 [+0.108, +0.168] | 85% [80, 90] |

References:
- Within ProGen2: base–xlarge 0.819, large–xlarge 0.821.
- Cross-family the other way: 15B–xlarge 0.618.
- Across assays, lower 650M–xlarge residual correlation goes with a larger held-out gain from the cross-family blend: Spearman −0.41 [−0.53, −0.29].

**Verdict: holds.** Cross-family errors are less correlated than within-family errors, by 0.09 to 0.15, in about 80% of assays.
- Low residual correlation alone does not pick the best partner. ProGen2-small has the second-lowest residual correlation but makes the weakest blend (0.443 at its best w, all assays). The partner's own accuracy matters too.

## 5. Gated cross-family (run because task 3 beats 650M)

| rule | mean ρ [CI] | vs 650M [CI] | vs ungated T3 [CI] | params [CI] |
|---|---|---|---|---|
| depth-gated z(650M) + w·z(ProGen2 M) | 0.463 [0.441, 0.485] | +0.024 [+0.013, +0.036] | +0.000 [−0.003, +0.003] | 5.81 [5.45, 6.13] |

**Fold choices:** t = 320, 192, 191, 126, 320; M = xlarge in every fold; w = 0.95–1.10.

**Verdict:** gating matches the ungated cross-family accuracy for 18% less compute. Again it saves compute without adding accuracy.

## 6. Pareto table (`plots/gated/pareto.png`, checked against this table)

| rule | params | mean ρ [CI] | vs 650M [CI] | frontier |
|---|---|---|---|---|
| always 650M | 0.65 | 0.439 [0.413, 0.466] | n/a | **yes** |
| T5 depth-gated 650M + ProGen2-xlarge | 5.81 | 0.463 [0.441, 0.485] | +0.024 [+0.013, +0.036] | **yes** |
| T3 650M + ProGen2-xlarge | 7.05 | 0.463 [0.441, 0.485] | +0.024 [+0.014, +0.034] | no (T5 equal, cheaper) |
| T1 depth-gated 650M/15B blend | 11.97 | 0.457 [0.432, 0.482] | +0.018 [+0.011, +0.025] | no |
| T2 viral-or-shallow gated blend | 12.11 | 0.457 [0.432, 0.482] | +0.018 [+0.011, +0.026] | no |
| always 15B | 15.00 | 0.426 [0.402, 0.449] | −0.013 [−0.027, +0.001] | no |
| 650M+15B blend | 15.65 | 0.457 [0.433, 0.482] | +0.018 [+0.012, +0.025] | no |
| oracle best single ESM-2 size (uses labels; needs all six) | 18.84 | 0.489 [0.465, 0.513] | +0.050 [+0.041, +0.060] | not eligible |
| T3 650M + 15B + ProGen2-xlarge | 22.05 | 0.471 [0.449, 0.493] | +0.032 [+0.022, +0.043] | **yes** |

**Verdict:** the frontier is 650M alone, then 650M + ProGen2-xlarge (gated or not), then 650M + 15B + xlarge.
- Every 650M/15B-only rule is dominated by the cross-family blend, which is cheaper and at least as accurate.
- T5 and T3 differ by 0.0001 in accuracy. T5 is on the frontier only because it is cheaper.

## Blockers

- **Compute measure.** Compute is counted as summed parameters, not FLOPs. In ProteinGym, ESM-2 (masked marginals) and ProGen2 (autoregressive, one pass per variant) score at different costs per parameter, so the 7.05B vs 15.65B comparison is approximate.
- **Gate ties.** Gate thresholds are ties over intervals between observed Neff/L values; the smallest tied t is taken. Fold 4 picks t = ∞ in T1 and T2.
- **Three-way grid.** It is coarser (step 0.1) than the other grids, so the three-way result may be slightly understated.
- **What the CIs cover.** They resample assays with the folds fixed; fold-assignment variance is not included. No multiple-testing correction was applied across the nine rules.
- **Residual correlation.** It is a partial Spearman given DMS. It mixes shared model bias with shared assay noise and does not separate them.
- **Degenerate assay.** In SPG1_STRSG_Wu_2016, ProGen2-large and -xlarge scores are identical in the source file, so their residual correlation there is 1. This does not affect any rule, because no rule combines those two models.

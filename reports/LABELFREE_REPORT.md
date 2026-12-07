# Label-free per-protein ensemble weighting (95 ProteinGym models, held-out over 216 assays)

**Task 0 verdict: the gate passes, but only just.**
- Spectral weights (c) beat the plain average (b) by **+0.0047 [+0.0030, +0.0065]**, so all tasks were run.
- Every label-free ensemble loses to the single best model chosen on training folds, VenusREM: (b) by −0.013 [−0.026, −0.000], (c) by −0.008 [−0.021, +0.005], (d) by −0.006 [−0.018, +0.006].
- Model agreement does reveal accuracy in broad strokes, but not among the best models.

**Setup**
- Script: `scripts/13_labelfree.py`.
- Each assay file is read on its own; all models × all variants are never held in memory at once.
- Folds: the same five v2 folds as before. Bootstrap: 2,000 assay resamples, seed 0, folds held fixed.
- Reproducibility: run twice, and all 15 CSVs in `results/labelfree/` are byte-identical. A third run, made only to redraw the figure, matched too.
- Checks:
  - For the 11 models the project already used, per-assay Spearman from the zip matches `per_assay_per_model_spearman.csv` within 0.0017. This is the subset's rounding, the same size as SCOUT's official cross-check.
  - The spectral weights for 3 assays were rebuilt by an independent power iteration (asserted).

## Model inventory

- `raw/zero_shot_substitutions_scores.zip` holds **95 models** with per-variant scores. **All 95 cover all 216 assays**, with no missing values and no constant columns, and all 95 are used.
- One assay file has an extra non-model column, `DMS_bin_score`, which was excluded.
- **Orientation:** no model needed flipping. The check is each model's correlation with the mean of all other models, per assay (labels not used); a model would be flipped if that correlation were negative in most assays.
  - The median correlation runs from 0.36 (ProteinMPNN) to 0.93 (S2F_MSA), with one exception.
  - The exception is xTrimoPGLM-7B-CLM: median 0.03, negative in 40% of assays. It is a genuinely weak model, not a data error. Its mean Spearman is 0.088, matching the official table. (c) gives it ρ̂ = 0.10, so it is down-weighted correctly.
  - The next most discordant model, ProtGPT2, disagrees with the consensus in 6% of assays.
- **Families (25, used for (d)):**
  - MSA alignment-based (8): Site-Independent, EVmutation, DeepSequence ×2, EVE ×2, GEMME, SiteRM
  - MSA Transformer (2); PoET (1); Tranception/TranceptEVE (9)
  - ESM-1 (3); ESM-2 (6); ESM3/ESM-C (3)
  - ProGen2 (5); ProGen3 (6); RITA (4); xTrimoPGLM (7); CARP (4); UniRep (2); Wavenet (1); ProtGPT2 (1); VESPA (3)
  - Inverse folding: ESM-IF1, ProteinMPNN, MIF, MIF-ST (4)
  - ProtSSN (10); SaProt (2); ProSST (6); S2F/S3F (4)
  - MULAN, VenusREM, ESCOTT, RSALOR (1 each)
- Full table: `inventory.csv`.

**How rules (c) and (d) work**
- (c): the diagonal of the correlation matrix is replaced by its rank-one fit, iterating diag ← λv² to convergence. Then ρ̂ = √λ·v, the weights are ρ̂, and the sign is set so the weights sum positive.
- (d), the Jaffe-style variant: z-scores are averaged within each family, the 25 family representatives are re-standardised, and (c) is applied across them.

## Tasks 1 and 4: held-out results

| rule | mean ρ [CI] | vs (b) average [CI] | vs (a) best single [CI] | models |
|---|---|---|---|---|
| (a) best single on training folds (VenusREM, all 5 folds) | **0.535 [0.513, 0.555]** | +0.013 [+0.000, +0.026] | n/a | 1 |
| (b) plain average of all 95 | 0.522 [0.502, 0.542] | n/a | −0.013 [−0.026, −0.000] | 95 |
| (c) spectral weights | 0.527 [0.507, 0.547] | +0.005 [+0.003, +0.007] | −0.008 [−0.021, +0.005] | 95 |
| (d) family-aware spectral | 0.529 [0.508, 0.549] | +0.007 [+0.005, +0.009] | −0.006 [−0.018, +0.006] | 95 |
| (f) top-k of (c) (k = 20 in every fold) | 0.518 [0.497, 0.539] | −0.004 [−0.010, +0.001] | −0.017 [−0.032, −0.002] | 20 |
| (f) top-k families of (d) (k = 20 families in every fold) | 0.529 [0.509, 0.549] | +0.007 [+0.004, +0.010] | −0.006 [−0.018, +0.007] | 82 (mean) |
| (e) oracle weights, **USES LABELS**, in-sample upper bound | 0.764 [0.745, 0.781] | +0.242 | +0.229 | 95 |

Top-k with a smaller k is worse still. For (c), fixed k = 3, 5 and 10 lose 0.006–0.007 to (b) (`task1_4_heldout.csv`).

**Gain over (b) by subgroup**

| subgroup | (c) − (b) | (d) − (b) |
|---|---|---|
| Neff/L quartiles Q1 / Q2 / Q3 / Q4 | +0.006 / +0.006 / +0.003 / +0.003 | +0.010 / +0.006 / +0.007 / +0.004 |
| Virus | +0.016 [+0.011, +0.020] | +0.017 |
| Human / Eukaryote / Prokaryote | +0.002 to +0.005 | +0.004 to +0.007 |

Every one of these CIs excludes 0 except (c) on Prokaryote (`task4_by_quartile_taxon.csv`).

**Verdict:**
- Label-free weighting beats plain averaging consistently but by little (+0.005 to +0.007).
- Neither beats picking the one best model on training data.
- Keeping only the "most trusted" models hurts.

## Task 2: does agreement reveal accuracy? (estimated ρ̂ from (c) vs actual per-assay Spearman)

| quantity | estimate [CI] | random baseline |
|---|---|---|
| Pearson(ρ̂, actual), per assay, mean | **0.70 [0.67, 0.73]** | 0 |
| Spearman(ρ̂, actual), per assay, mean | 0.57 [0.54, 0.61] | 0 |
| Spearman within each assay's actual top-5 models, mean | **−0.10 [−0.17, −0.04]** | 0 |
| estimated best model = actual best model | 3.2% [0.9, 6.0] | 1.1% |
| estimated best model is in the actual top 5 | 13% [8, 18] | 5.3% |
| actual ρ of estimated best − actual ρ of a random model | +0.098 [+0.090, +0.107] | n/a |
| actual ρ of estimated best − (a) VenusREM | −0.030 [−0.045, −0.015] | n/a |

**Verdict: partly.** Agreement separates good models from poor ones: r = 0.70, and the estimated best beats a random model by +0.10. It does not rank the good models, and within the top 5 it is slightly *inverted*.
- The models with the highest ρ̂ are consensus hubs that mix MSA and language-model signals: S2F/S3F-MSA, PoET, TranceptEVE (mean ρ̂ 0.89–0.92). The actually most accurate model, VenusREM, has ρ̂ 0.82.
- `rho_estimated_vs_actual.png` was checked against this table. ρ̂ is inflated (most points sit at 0.8–1.0) because shared errors look like shared signal.

## Task 3: where independence breaks (residual correlation given DMS, **uses labels, for diagnosis only**)

| quantity | estimate [CI] |
|---|---|
| within-family residual correlation | 0.742 [0.735, 0.748] |
| cross-family residual correlation | 0.521 [0.508, 0.534] |
| Spearman(assay's mean residual correlation, gain (c) − (b)) | **−0.36 [−0.48, −0.24]** |
| gain (c) − (b): high-dependence half / low-dependence half | +0.0015 [+0.0004, +0.0027] / +0.0078 [+0.0047, +0.0112] |
| gain (d) − (b): high-dependence half / low-dependence half | +0.0037 [+0.0022, +0.0052] / +0.0100 [+0.0072, +0.0131] |
| 75 assays where (c) loses to (b): (c) − (b) / (d) − (b) | −0.006 [−0.008, −0.004] / **+0.004 [+0.001, +0.007]** |

**Verdict: holds.**
- More dependence means less gain, as predicted.
- (d) recovers the gain where (c) fails.
- Cross-family errors still correlate at 0.52. Collapsing families removes the within-family blocks (0.92 inside ProtSSN, 0.96 inside MSA Transformer) but not the shared error across families. That is why ρ̂ cannot rank the top models.

## Task 5: comparison with the project's blends and the official table (local `raw/` file, nothing fetched)

| rule | mean ρ [CI] | ProteinGym aggregate | official models above (of 97) | vs (b) [CI] |
|---|---|---|---|---|
| official best single: AIDO Protein-RAG (16B; not in the zip) | 0.542 [0.522, 0.562] | 0.517 | 0 | +0.020 [+0.012, +0.029] |
| (a) VenusREM | 0.535 | 0.514 | 2 | +0.013 |
| (d) family-aware spectral | 0.529 | 0.507 | 2 | +0.007 |
| (c) spectral | 0.527 | 0.503 | 2 | +0.005 |
| (b) plain average | 0.522 | 0.501 | 3 | n/a |
| 650M + 15B + ProGen2-xlarge (`results/gated`) | 0.471 | 0.445 | 23 | −0.051 [−0.062, −0.042] |
| 650M + ProGen2-xlarge (`results/gated`) | 0.463 | 0.438 | 25 | −0.059 [−0.069, −0.050] |

**Verdict:**
- The 95-model label-free ensembles rank third on these 216 assays, behind AIDO Protein-RAG and VenusREM.
- They beat the project's ESM-2/ProGen2 blends by about 0.06, but cannot beat the best single models.

## Task 6: cost (accuracy at a stated cost; `labelfree_pareto.png`, checked against this table)

| rule | models run per protein |
|---|---|
| (a) best single, official best | 1 |
| project blends | 2–3 |
| top-k of (c) | 20 |
| top-k families of (d) | 73–90 (mean 82) |
| (b), (c), (d), oracle | 95 |

- The rules using all 95 models cost 95 scoring runs per protein, more in practice. Several columns are themselves ensembles (for example ESM-1v-ensemble and ProtSSN-ensemble), and scoring types differ in passes per run (masked marginals vs one autoregressive pass per variant).
- **The only label-free frontier point is the single best model.** No ensemble here buys accuracy at any cost.

## Blockers: which steps touched labels, and why

- **Label-free:** inventory, orientation, z-scoring, all weights in (b), (c), (d) and the top-k choice of which models to keep, and ρ̂ itself.
- **Labels used:**
  - Per-assay Spearman, to evaluate every rule.
  - Choosing (a) and k: training folds only, applied to held-out folds.
  - The oracle (e): in-sample on each assay's own labels, an upper bound only.
  - The task-2 comparison of ρ̂ against actual Spearman, for evaluation.
  - The task-3 residual correlations, for diagnosis only. Nothing from task 3 feeds back into any rule.
- **Small effects:** the (c) and (d) gains over (b) are a few thousandths, though consistent.
- **Optimistic (a):** the training folds picked the same model (VenusREM) every time. That choice uses labels from the other 172 assays, which a truly new protein would also have. So (a) is fair, but it is not label-free across the benchmark.
- **Weights:** they follow the brief, ∝ eigenvector entries. The independence-optimal weights ρ/(1−ρ²) were not tried.
- **Families** are my grouping by model lineage (listed above). A different grouping would change (d).
- **Not done:** multiple-testing correction across subgroups, and any check of whether weighting within ProteinGym's own model-type categories would differ.

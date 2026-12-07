# IMLO depth-argmax report

## Frozen choices (written before any result was computed)

Discovery family: ESM-2. Replication families: ProGen2, ProGen3, RITA, CARP, Tranception-noR. Every table keeps this split. ESM-2 is never included in a pooled estimate.

**Data and map**
- Scores: `raw/DMS_substitutions_Spearman_DMS_level.csv`. The family -> checkpoint -> score-column map and parameter counts are read unchanged from `results/crossfam/param_counts.csv` (columns `score_column`, `used_c`). Script 23 reads that file and copies it to `results/crossfam_depth/map_used.csv`. It does not rebuild the map.
- Parameter count x = log10(`used_c`), which is the non-embedding count. For ProGen3 this is the total count, not the active count, as in the cross-family run. ProGen2 M and Base share one count (764,705,280). Both are kept as a replicate pair at the same x.
- Depth: `MSA_Neff_L`. Inspection showed it is already length-normalized: it equals `MSA_N_eff / MSA_len` (median ratio 1.00). d = log10(MSA_Neff_L). ProteinGym's `MSA_Neff_L_category` (Low/Medium/High) is kept for confound check 3.
- Assays: 216. SPG1_STRSG_Olson_2014 has MSA_Neff_L = 0.0, so log10 is undefined, and it is excluded from every analysis. The brief asks for quartiles over 217 assays; that is not possible on a log scale (see Deviations).
- Cluster: `UniProt_ID`. Taxon: `taxon` (Human / Prokaryote / Eukaryote / Virus).

**Randomness and compute**
- Seed 0 for all random draws (numpy `default_rng`, separate `SeedSequence(0)` children per analysis). 10,000 bootstrap resamples and 10,000 permutations.
- Bootstrap = resample UniProt clusters with replacement. Each resample takes all assays of each drawn protein. The same resample is used for all families within one analysis. CIs are 2.5/97.5 percentiles.
- Single process, BLAS threads capped at 2.

**Task 1 (descriptive argmax table)**
- Quartile edges are the 25/50/75% quantiles of d over the 216 assays. They are computed once and reused for every family. Q1 = shallowest (d <= q25), Q4 = deepest.
- Per family x quartile: mean Spearman of every checkpoint, plus n assays and n proteins.
- Best checkpoint = argmax of the quartile mean on the full quartile data. It is fixed, not re-selected per resample. Ties go to the smaller checkpoint.
- Diff = largest minus best, per assay, then averaged. CI comes from a UniProt-clustered bootstrap within the quartile's assays.
- A cell counts as significant only if best != largest and the CI excludes zero.

**Task 2 (primary, gate G4)**
- beta_{i,f} = OLS slope of Spearman on x across all of family f's checkpoints for assay i.
- z_i = (d_i - mean d) / sd d over the 216 assays (sd with ddof = 1). z is not restandardized in subsets.
- gamma_f = OLS slope in beta_{i,f} = a_f + gamma_f z_i + eps.
- CI: UniProt-clustered bootstrap. SE_f = bootstrap SD of gamma_f.
- Permutation: within each taxon, permute z across assays. Each iteration uses one permutation for all families. One-sided p (H1: gamma < 0) = (1 + #{gamma_perm <= gamma_obs}) / (1 + 10,000). A two-sided p is also reported.
- Pooled replication gamma: DerSimonian-Laird random-effects meta-analysis of the 5 replication gamma_f with variances SE_f^2. 95% CI = estimate +/- 1.96 SE_RE. tau^2 and I^2 are reported.
- Sensitivity: the five families share the same assays, so their gammas are correlated. A joint-bootstrap percentile CI of the pooled estimate is also reported, recomputing all five gammas on each common resample with weights held at their full-data values. It does not decide the gate.
- **G4 passes only if (a) the DL pooled CI upper bound < 0 AND (b) gamma_f < 0 (point estimate) in at least 4 of the 5 replication families.** Anything else is FAIL.

**Task 3 (confound checks, one row each)**
Each check recomputes gamma_f for all six families with a clustered-bootstrap CI and the pooled DL replication estimate. G4's (a) and (b) are evaluated per row. No permutation tests are run for the confound rows.
1. Taxon fixed effects: beta ~ 1 + z + taxon dummies (reference = Human).
2. Drop viral: remove taxon == Virus. z values are unchanged.
3. Category in place of z: Low = 0, Medium = 1, High = 2. gamma is per category step, so its units differ from the z rows.
4. Mean-score control: beta ~ 1 + z + m, where m_{i,f} = assay i's mean Spearman over family f's checkpoints, standardized within family.
5. Leave-one-protein-out: drop each UniProt in turn (all its assays). Recompute the five replication gammas and the DL pooled estimate, with variances held at the full-data bootstrap SE_f^2 (no re-bootstrap per drop). Report the min and max pooled gamma and which protein gives each. The same is done for ESM-2's gamma.
- Pre-stated reading rule from the brief: if gamma survives checks 1 and 4 but dies under check 2, it is reported as a viral effect.

**Outputs**
`results/crossfam_depth/argmax_table.csv`, `slopes.csv`, `confounds.csv`; `plots/crossfam_depth/argmax_heatmap.png`, `slopes_forest.png`.

---

## G4: FAIL

**G4 FAIL on both criteria.** (a) The pooled replication gamma is +0.0076 [0.0002, 0.0149] (DL random effects). Its CI excludes zero on the *positive* side, opposite to the hypothesis. (b) 0 of 5 replication families have gamma < 0 (needed: at least 4). The discovery family alone points the hypothesized way: ESM-2 gamma = -0.0071 [-0.0188, 0.0047], CI includes zero, one-sided permutation p = 0.031.

Setup checks: `MSA_Neff_L` = `MSA_N_eff / MSA_len` (median ratio 1.000; 94% of assays within 1%; range 0.91-1.08), so it is already length-normalized. `MSA_Neff_L_category` is identical in both raw files (217/217). There are 216 assays and 186 UniProt clusters. Quartile edges of log10 Neff_L: 0.332 / 1.486 / 2.219. All runs used seed 0 on 2 BLAS threads; the full script runs in 24 s.

## Task 1: best checkpoint by depth quartile (216 assays)

L-B = largest minus best, mean over assays, with a UniProt-clustered 95% CI (10,000 resamples). When best = largest the difference is identically 0. The checkpoint means are in `results/crossfam_depth/argmax_table.csv`.

| Family | Q1 (shallowest; n=55, 48 prot) | Q2 (n=53, 41 prot) | Q3 (n=55, 51 prot) | Q4 (deepest; n=53, 47 prot) |
|---|---|---|---|---|
| **ESM-2 (discovery)** | 15B 0.3545 = largest | 650M 0.4404; L-B -0.0129 [-0.0437, 0.0209] | **650M 0.4806; L-B -0.0243 [-0.0441, -0.0039]** | **650M 0.5163; L-B -0.0504 [-0.0888, -0.0160]** |
| ProGen2 | L 0.3353; L-B -0.0076 [-0.0439, 0.0298] | XL 0.3776 = largest | XL 0.4846 = largest | XL 0.4335 = largest |
| ProGen3 | 3B 0.3488 = largest | 1B 0.3758; L-B -0.0017 [-0.0159, 0.0131] | 3B 0.4735 = largest | 3B 0.4487 = largest |
| RITA | L 0.3319; L-B -0.0021 [-0.0159, 0.0136] | XL 0.3572 = largest | XL 0.4563 = largest | XL 0.3939 = largest |
| CARP | 640M 0.3097 = largest | 640M 0.3774 = largest | 640M 0.4485 = largest | 640M 0.4276 = largest |
| Tranception-noR | L 0.3410 = largest | L 0.3392 = largest | L 0.4510 = largest | L 0.4112 = largest |

- ESM-2, Q1: 15B (0.3545) is best, beating 650M (0.3210) by +0.0335. This reproduces the +0.034 cited in the brief.
- ESM-2, Q3 and Q4: the largest checkpoint is significantly below the best (650M). These are the only 2 of 24 cells where the CI excludes zero.
- Replication families: in all 20 cells the largest checkpoint is either the best, or below the best with a CI that includes zero (3 cells: ProGen2 Q1, ProGen3 Q2, RITA Q1).

## Task 2: per-assay scaling slope vs depth (primary)

beta_{i,f} = OLS slope of Spearman on log10(params). gamma_f = change in beta per 1 SD of log10 Neff_L. The analysis uses 216 assays and 186 proteins; CIs come from a UniProt-clustered bootstrap with 10,000 resamples. Permutation p-values come from 10,000 within-taxon shuffles of z.

| Row | Group | Ckpts | Mean slope a_f | gamma_f [95% CI] | perm. p one-sided (gamma<0) | perm. p two-sided | perm. null median |
|---|---|---|---|---|---|---|---|
| ESM-2 | discovery | 6 | 0.0640 | -0.0071 [-0.0188, 0.0047] | 0.031 | 0.062 | +0.0015 |
| ProGen2 | replication | 5 | 0.0342 | +0.0021 [-0.0143, 0.0176] | 0.199 | 0.398 | +0.0069 |
| ProGen3 | replication | 6 | 0.0975 | +0.0022 [-0.0257, 0.0313] | 0.788 | 0.424 | -0.0056 |
| RITA | replication | 4 | 0.0649 | +0.0076 [-0.0069, 0.0235] | 0.729 | 0.542 | +0.0028 |
| CARP | replication | 4 | 0.1006 | +0.0123 [0.0009, 0.0245] | 0.989 | 0.022 | +0.0011 |
| Tranception-noR | replication | 3 | 0.0926 | +0.0048 [-0.0178, 0.0273] | 0.637 | 0.727 | +0.0010 |
| **Pooled replication (DL)** | replication | | | **+0.0076 [0.0002, 0.0149]**; tau^2 = 0, I^2 = 0 | 0.863 | | |

- Joint-bootstrap CI of the pooled estimate (sensitivity for shared assays): [-0.0018, 0.0180]. This interval includes zero, so the positive-side DL interval depends on treating the five families as independent.
- The within-taxon permutation keeps each taxon's mean depth fixed, so the null distribution of gamma is not centred on 0 (see the null median column). One-sided p = P(null <= observed). Two-sided p = 2 x the smaller tail.
- ESM-2's two tests disagree. The clustered-bootstrap CI includes zero, but the one-sided permutation p is 0.031. The permutation does not preserve UniProt clustering.
- Two identical runs from scratch gave byte-identical CSVs (md5 match).

## Task 3: confound checks

Each row shows gamma_f [95% clustered CI]. A G4 verdict is given for each row.

| Check | n assays / prot | ESM-2 (discovery) | ProGen2 | ProGen3 | RITA | CARP | Tranception-noR | Pooled replication (DL) | rep. gamma<0 | G4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 primary (z) | 216 / 186 | -0.0071 [-0.0188, 0.0047] | +0.0021 [-0.0143, 0.0176] | +0.0022 [-0.0257, 0.0313] | +0.0076 [-0.0069, 0.0235] | +0.0123 [0.0009, 0.0245] | +0.0048 [-0.0178, 0.0273] | +0.0076 [0.0002, 0.0149] | 0/5 | FAIL |
| 1 taxon fixed effects | 216 / 186 | -0.0093 [-0.0215, 0.0029] | -0.0052 [-0.0201, 0.0099] | +0.0085 [-0.0189, 0.0371] | +0.0055 [-0.0095, 0.0215] | +0.0122 [0.0009, 0.0242] | +0.0043 [-0.0184, 0.0277] | +0.0056 [-0.0016, 0.0129] | 1/5 | FAIL |
| 2 drop viral | 185 / 158 | -0.0056 [-0.0186, 0.0079] | +0.0034 [-0.0141, 0.0204] | -0.0010 [-0.0310, 0.0321] | +0.0078 [-0.0085, 0.0259] | +0.0112 [-0.0011, 0.0239] | +0.0073 [-0.0163, 0.0318] | +0.0076 [-0.0003, 0.0156] | 1/5 | FAIL |
| 3 category 0/1/2 (per step) | 216 / 186 | -0.0103 [-0.0289, 0.0083] | +0.0012 [-0.0217, 0.0234] | +0.0086 [-0.0358, 0.0534] | +0.0044 [-0.0171, 0.0269] | +0.0151 [-0.0031, 0.0341] | +0.0052 [-0.0288, 0.0418] | +0.0077 [-0.0034, 0.0188] | 0/5 | FAIL |
| 4 control for assay mean score | 216 / 186 | -0.0068 [-0.0191, 0.0061] | +0.0082 [-0.0091, 0.0248] | +0.0113 [-0.0147, 0.0393] | +0.0099 [-0.0057, 0.0272] | +0.0054 [-0.0057, 0.0175] | +0.0111 [-0.0116, 0.0348] | +0.0079 [0.0005, 0.0154] | 0/5 | FAIL |

**Check 5, leave-one-protein-out (186 drops).** Pooled replication gamma ranges from +0.0063 (dropping TADBP_HUMAN) to +0.0094 (dropping P53_HUMAN), and is >= 0 in 186/186 drops. ESM-2 gamma ranges from -0.0083 (dropping DLG4_HUMAN) to -0.0027 (dropping P53_HUMAN), and is < 0 in 186/186 drops.

- The viral-effect reading rule does not apply, because gamma is not negative in the primary row.
- No confound row passes G4. ESM-2's gamma is negative in every row, and its CI includes zero in every row.

## Deviations

1. **216 assays, not 217.** SPG1_STRSG_Olson_2014 has MSA_Neff_L = 0.0, so log10 is undefined. It is excluded from every task, including the Task 1 quartile edges.
2. **Map source.** Script 20 saves only raw parameter counts (`param_counts_raw.json`). The family -> checkpoint -> score-column map and the counts actually used were written by script 21 (Task 0) to `results/crossfam/param_counts.csv`. That file was read unchanged and copied to `results/crossfam_depth/map_used.csv`. Nothing was rebuilt.
3. **Pooled CI and shared assays.** The DL meta-analysis treats the five family estimates as independent, but they are computed on the same assays. The joint-bootstrap CI is therefore reported alongside. It does not change G4: criterion (b) fails at 0/5 regardless.
4. **No permutation p-values for confound rows.** They have clustered-bootstrap CIs only, as frozen.
5. **LOPO weights.** Leave-one-protein-out holds the DL variances at their full-data bootstrap values instead of re-bootstrapping per drop, as frozen.
6. **Task 1 degenerate cells.** When the best checkpoint is the largest, "largest minus best" is identically 0 and its CI is [0, 0].
7. **Two-sided permutation p.** The frozen choices specified a two-sided p without a definition. The first run used |null| >= |observed|, which is invalid because the null is not centred on 0. It was replaced by 2 x the smaller tail before the report was finalized. The one-sided p, which is the frozen test, is unchanged.
8. **Extra output files.** `argmax_means_long.csv`, `slopes_per_assay.csv`, `setup.csv` and `map_used.csv` were added. No existing file was modified. The only file read from `results/crossfam/` was `param_counts.csv`.

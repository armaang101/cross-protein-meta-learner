# SCOUT REPORT — pLM inverse scaling on ProteinGym (written 2026-11-25)

All paths are relative to `~/proteingym/` (`C:\Users\Hemant Goyal\proteingym\`).

## Task 1 — Novelty check (INCOMPLETE, see Blockers)

### Search strings run (web search engine)
| # | Query | Result |
|---|---|---|
| 1 | inverse scaling protein language model fitness | relevant hits (below) |
| 2 | toy model inverse scaling protein language model | no toy/analytical model found |
| 3 | why larger protein language models worse zero-shot DMS | relevant hits (below) |
| 4 | capacity likelihood fitness tradeoff theorem protein | nothing relevant (biophysics papers only) |
| 5 | optimal model size MSA depth protein language model | no rule mapping MSA depth to optimal size; Spinner et al. is closest |
| 6 | analytical model peak model size fitness prediction | nothing relevant (population genetics only) |
| 7 | phylogenetic bias likelihood protein language model theory | Ding & Steinhardt, Pugh et al., Gordon et al. |
| 8 | arxiv 2602.01845 protein language model | identified (Proust, below) |
| 9 | arxiv 2510.07286 protein language model scaling | could not identify the paper |
| 10 | solvable model protein language model likelihood fitness non-monotonic model size (extended) | only Hou et al.; no solvable model |
| 11 | theory why protein language model zero-shot variant effect prediction peaks at intermediate model size (extended) | Pugh et al.; epistasis preprint (below) |
| 12 | openreview MLSB protein language model scaling fitness prediction decline larger models | no MLSB submission surfaced; Li et al. "Feature Reuse and Scaling" |
| 13 | statistical physics Potts model memorization protein language model capacity fitness prediction | nothing relevant to model-size scaling |

Citation crawl (Semantic Scholar API): citing-paper lists retrieved for Hou 2026 (20 citations), Gordon 2024 (40), Pugh 2025 (13) and Fournier/AMPLIFY (53). **Not finished** for Weinstein 2022 and ProGen2 (rate-limited, HTTP 429). The keyword screen of the retrieved citing papers was also not completed. Raw data so far is in `C:\temp\claude\ad715def2e61e087\eb548b44-e46b-432c-a8fc-8397d8a67fde\scratchpad\cites.json`, but that scratchpad folder may be cleared.

**Not searched:** OpenReview directly (MLSB/GEM/GenBio/NeurIPS workshop venue listings), Google Scholar, GitHub, or arXiv/bioRxiv native search. Only web search plus Semantic Scholar were used.

### Relevant hits (based on search snippets, not full-text reads)
- **Hou, Liu, Zafar, Shen**, *Understanding Language Model Scaling on Protein Fitness Prediction*. bioRxiv 10.1101/2025.04.25.650688 (v1–v3, 2025); Nat. Comput. Sci. 2026. https://www.biorxiv.org/content/10.1101/2025.04.25.650688v3.full. Empirical paper with a mechanistic argument: larger models assign higher wild-type likelihood, and performance is best at a moderate likelihood, so "likelihood level, not size" drives performance. As far as the snippets show, it gives no analytical prediction of where the peak sits.
- **Spinner et al.**, *Scaling and Data Saturation in Protein Language Models*. arXiv 2507.22210 (2025). https://arxiv.org/abs/2507.22210. Empirical. Studies scaling with **pretraining data** (UniRef snapshots) and **stratifies by MSA depth (Neff/L)**: low-depth proteins get worse with later snapshots, while medium- and high-depth proteins improve. This is the closest result to a depth-dependent covariate, but it is about data scaling, not model size, and it has no analytical model.
- **Pugh, Nuñez-Valencia, Dias, Frazer**, *From Likelihood to Fitness* (NeurIPS 2025). https://www.biorxiv.org/content/10.1101/2025.05.20.655154v2.full. Argues that likelihood reflects phylogeny and sampling bias more as capacity grows. Proposes a post-hoc correction that reverses the plateau.
- **Gordon, Lu, Abbeel**, *Protein Language Model Fitness Is a Matter of Preference* (ICLR 2025). Finds that wild-type preference (likelihood) predicts performance, and both over- and under-preferred sequences hurt.
- **Ding & Steinhardt**, *Protein language models are biased by unequal sequence sampling across the tree of life* (ICLR 2024 workshop; bioRxiv 2024.03.07.584001). Shows species bias in ESM2/ProGen2 likelihoods across sizes.
- **Catrina et al.**, *Reverse Distillation: Consistently Scaling Protein Language Model Representations* (ICLR 2026; arXiv 2603.07710). Method paper: notes non-monotonic pLM scaling and proposes nested embeddings. Not an analytical model.
- Preprint on epistasis, *Protein Language Models Capture Structural and Functional Epistasis in a Zero-Shot Setting* (bioRxiv 2025.09.14.676130). Authors not captured. Reports a rise up to about 650M then a plateau or decline, attributed informally to overfitting.
- **Eris**, *No Generation without Representation* (Proust, arXiv 2602.01845, Feb 2026). Causal pLM for fitness prediction. Not about the scaling peak.
- **Li et al.**, *Feature Reuse and Scaling: Understanding Transfer Learning with Protein Language Models* (OpenReview). About transfer learning, not zero-shot. Not an analytical model.
- Related only: *Are Protein Language Models Compute Optimal?* (arXiv 2406.07249); *Training Compute-Optimal Protein Language Models* (arXiv 2411.02142 / bioRxiv 2024.06.06.597716); Ravuri & Lawrence, inference-only dropout (arXiv 2506.14793).

### Verdict
**Provisionally open, not confirmed.** None of the searches above turned up a paper that gives an analytical, solvable or toy model that both (a) reproduces the inverted-U against model size and (b) predicts where the peak sits from a measurable covariate. The gap is **partially occupied** by Hou et al., whose likelihood-level mechanism is qualitative and empirical, and by Spinner et al., who stratify by Neff/L but along the data axis. Given the untried sources listed above, this should not yet be treated as a confirmed novelty finding.

## Task 2 — Data inventory

ProteinGym **v1.3** (https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/).

| File | Size (bytes) | Source |
|---|---|---|
| `raw/DMS_substitutions.csv` | 208,734 | GitHub `reference_files/` |
| `raw/zero_shot_substitutions_scores.zip` | 1,911,045,703 (1.9 GB; 5.20 GB unzipped, 217 CSVs) | marks.hms.harvard.edu v1.3. The README says 4.4 GB, but the server's actual size is 1.9 GB. |
| `raw/DMS_substitutions_Spearman_DMS_level.csv` | 141,235 | GitHub official per-assay Spearman (used to cross-check) |
| `data/esm2_progen2_scores_subset.csv.gz` | 119,594,125 (**119.6 MB < 150 MB**) | extracted: DMS_id, mutant, DMS_score + 11 model columns |

**Reference-file coverage** (217 assays; `results/reference_column_coverage.csv`): `MSA_Neff_L`, `MSA_N_eff`, `MSA_num_seqs`, `MSA_Neff_L_category`, `taxon`, `source_organism`, `seq_len`, `MSA_len` and `coarse_selection_type` are non-null in **217/217** assays. `selection_type` is non-null in 198/217.
- taxon: Human 96, Prokaryote 50, Eukaryote 40, Virus 31.
- MSA_Neff_L_category: Medium 109, High 72, Low 36.
- Some assays have MSA_Neff_L ≈ 0, which produced log10 divide-by-zero warnings in the covariate correlations.

**Zero-shot score columns** (one CSV per assay, columns `mutant, mutated_sequence, DMS_score, DMS_score_bin, …`):
`ESM2_8M, ESM2_35M, ESM2_150M, ESM2_650M, ESM2_3B, ESM2_15B, Progen2_small, Progen2_medium, Progen2_base, Progen2_large, Progen2_xlarge`. All 11 are present in **all 217 assays**, with no nulls across 2,465,767 variants (`results/score_columns_per_assay.csv`). The assay IDs in the zip and the reference file match exactly.

## Task 3 — Reproduction and stratification

Scripts: `scripts/01_extract_subset.py`, `scripts/02_spearman_stratified.py`, run with pandas, scipy and matplotlib. Bootstrap: 5,000 resamples of assays, paired across model sizes. Logs: `results/01_extract_log.txt`, `results/02_analysis_log.txt`.
**Cross-check:** my per-assay Spearman matches the official ProteinGym DMS-level table to within a maximum absolute difference of 0.0017 (mean 0.00025) for all 11 models (`results/crosscheck_vs_official_DMS_level.csv`).

### Aggregate (217 assays, plain per-assay mean/median, 95% bootstrap CI)
| ESM-2 | mean [CI] | median [CI] | P(boot argmax) |
|---|---|---|---|
| 8M | 0.206 [0.177, 0.233] | 0.192 | 0 |
| 35M | 0.319 [0.288, 0.349] | 0.349 | 0 |
| 150M | 0.401 [0.371, 0.429] | 0.451 | 0 |
| **650M** | **0.438 [0.411, 0.465]** | **0.484** | 0.866 |
| 3B | 0.432 [0.407, 0.457] | 0.467 | 0.112 |
| 15B | 0.425 [0.401, 0.449] | 0.438 | 0.022 |

- **The 650M peak is confirmed** (mean 0.4382 vs 15B 0.4252, matching the brief). The paired 650M − 15B contrast is +0.013 with 95% CI [−0.0015, +0.027], so it narrowly includes 0.
- ProteinGym-style aggregate (UniProt → selection type → mean) also peaks at 650M: 0.414 vs 15B 0.400.

| ProGen2 | mean [CI] | median |
|---|---|---|
| small 151M | 0.344 [0.319, 0.369] | 0.365 |
| medium 764M | 0.392 [0.368, 0.416] | 0.408 |
| base 764M | 0.389 [0.363, 0.414] | 0.410 |
| large 2.7B | 0.392 [0.369, 0.415] | 0.406 |
| **xlarge 6.4B** | **0.406 [0.385, 0.427]** | 0.418 |

- **The ProGen2 base-peak claim is NOT reproduced on v1.3 data.** By both plain mean and the ProteinGym-style aggregate (xlarge 0.391 is highest), xlarge is highest. The curve is flat from medium to large, then rises.

### MSA-depth quartiles (MSA_Neff_L), ESM-2
Quartile edges: Q1 [0, 2.15] n=56; Q2 (2.15, 30.5] n=53; Q3 (30.5, 165.5] n=55; Q4 (165.5, 12395] n=53.

| Stratum | n | Peak (mean) | Peak (median) | P(boot peak = point peak) | peak − 15B [95% CI] |
|---|---|---|---|---|---|
| Q1 lowest Neff/L | 56 | **15B** (0.354) | 3B | 0.98 | 0 (peak is 15B) |
| Q2 | 53 | 650M (0.440) | 650M | 0.54 | +0.013 [−0.019, +0.041] |
| Q3 | 55 | 650M (0.481) | 650M | 0.87 | +0.024 [+0.004, +0.044] |
| Q4 highest Neff/L | 53 | 650M (0.516) | 650M | 0.93 | +0.050 [+0.024, +0.078] |
| Cat. Low | 36 | 15B | 650M | 0.64 | 0 |
| Cat. Medium | 109 | 3B | 3B | 0.41 | ≈0 [−0.012, +0.012] |
| Cat. High | 72 | 650M | 650M | 0.99 | +0.054 [+0.032, +0.077] |

**Answer to the key question (ESM-2):** yes. The peak shifts toward **smaller** models as MSA depth increases. In the lowest-depth quartile the largest model (15B) is best. In Q2–Q4 650M is best, and the penalty for 15B grows monotonically with depth (+0.013 → +0.024 → +0.050).
- Bootstrap peak-index difference Q4 − Q1 (independent resamples): 2.5/50/97.5 percentiles = −3 / −2 / −2, which excludes 0.
- Per-assay check: Spearman(log10 Neff/L, ρ15B − ρ650M) = −0.21 (p = 0.002). Spearman(log10 Neff/L, per-assay argmax size index) = −0.22 (p = 0.0009).
- Confound: the same contrast also correlates with log10(seq_len), ρ = +0.18 (p = 0.007), and it has not been disentangled from depth.

**ProGen2:** no systematic shift with depth. Peaks by quartile are large / xlarge / xlarge / xlarge, and the per-assay correlation with Neff/L is ρ = 0.05 (p = 0.48).

### Taxon
| Taxon | n | ESM-2 peak | peak − 15B [CI] | ProGen2 peak |
|---|---|---|---|---|
| Human | 96 | 650M | +0.026 [+0.006, +0.046] | **base** (xlarge −0.040 [CI excludes 0]) |
| Eukaryote | 40 | 650M | +0.016 [−0.009, +0.044] | xlarge |
| Prokaryote | 50 | 650M | +0.035 [+0.010, +0.062] | xlarge |
| Virus | 31 | **15B** | 0 | xlarge |

### Output files
- `results/per_assay_per_model_spearman.csv` (tidy table: 217 × 11 rows, with covariates and quartile)
- `results/stratified_peaks_summary.csv`, `results/stratified_curves_with_bootstrap_CI.csv`, `results/per_assay_contrast_vs_covariates.csv`, `results/Neff_L_quartile_edges.csv`
- Plots: `plots/ESM2_aggregate.png`, `plots/ESM2_by_Neff_L_quartile.png`, `plots/ESM2_by_Neff_L_category.png`, `plots/ESM2_by_taxon.png`, and the same four for `ProGen2_*.png`

## Blockers
1. **Task 1 is incomplete.** These were not searched: OpenReview venue listings (MLSB/GEM/GenBio/NeurIPS workshops), Google Scholar, GitHub, and native arXiv/bioRxiv search. The Weinstein 2022 and ProGen2 citation lists were not retrieved (Semantic Scholar rate limit), and the keyword screen of the retrieved citing papers was not finished. The hits above are based on search-engine snippets; no full texts were read. arXiv 2510.07286 (surfaced in search 1) could not be identified.
2. The ProGen2 "peak at base" premise does not hold on ProteinGym v1.3 aggregates.
3. The README size (4.4 GB) differs from the served file (1.9 GB). The file count (217) and columns are as expected.
4. The analysis Python environment is a venv in a temporary scratchpad. To re-run, install pandas, scipy, numpy and matplotlib.
5. The plots were generated but have not been visually inspected.

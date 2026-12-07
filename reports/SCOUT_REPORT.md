# SCOUT REPORT — pLM inverse scaling on ProteinGym (first written 2026-11-25; Task 1 expanded 2026-11-26)

All paths are relative to `~/proteingym/` (`C:\Users\Hemant Goyal\proteingym\`).

## Task 1 — Novelty check

### Verdict
**Partially occupied, not closed.** I found no published analytical, solvable or toy model that both (a) reproduces the inverted-U of zero-shot performance against **model size** and (b) predicts **where the peak sits** as a function of a measurable covariate such as MSA depth, N_eff, homolog count or wild-type likelihood.

Three pieces of prior work sit very close to this gap, so a paper would have to position itself carefully against each:
1. **Hou et al. (Nat. Comput. Sci. 2026; preprint full text read via PMC12330683)** already state the peak location *empirically, in likelihood space*. Performance across ESM-2 sizes is bell-shaped in wild-type NLL and peaks at **NLL ≈ 1.2 (p(sequence) ≈ 0.3)**. "Within the optimal likelihood range, all ESM2 models, regardless of size, perform comparably." Proteins with **more UniRef50 homologs get higher predicted likelihoods** (their Fig. 1B), and larger models give higher likelihoods. Chaining these gives the qualitative prediction that well-covered proteins overshoot the optimum at smaller sizes. They do not write that prediction down as a model of optimal size versus homolog count. The paper has no theory, analytical or toy-model content: the terms "theor", "analytic" and "toy" get 0 hits in the full text, and there is a single equation, which is a likelihood identity.
2. **Pugh et al. (NeurIPS 2025; full text read)** include a **1-D Ornstein–Uhlenbeck-tree selection+drift model**, taken from Weinstein et al. 2022: fitness f(x) = −α/2 (µ−x)², dx = α(µ−x)dt + s dW. They use it only to show that their averaging estimator (LFB) is unbiased and lowers variance by a factor of (1/n + (n−1)ρ/n). Model capacity enters only as a stated **hypothesis**: "better fit models capture [drift] more accurately", so larger models should benefit more from LFB. The model does not derive an inverted-U or a peak location.
3. **Weinstein et al. (NeurIPS 2022)** is the analytical non-identifiability / "blessings of misspecification" result that Pugh build on. It is already in your known list. As far as I checked, it argues that well-specified density estimators asymptotically fail to recover fitness. It does not model a finite-size peak against a covariate. I did not re-read its full text in this pass.

Two other papers are adjacent but not occupying the gap:
- **Gordon et al. (ICLR 2025 / MLSB 2024; full text read):** Their theorem concerns single-pass pseudo-log-likelihood computation, not scaling. They report an "inverse scaling law" between wild-type PLL and Spearman, and power-law-distributed influence of homologous training sequences. They describe the size effect informally as capacity-driven overfitting, without a quantitative model.
- **Spinner et al. (arXiv 2507.22210):** a data-scaling study (UniRef snapshots), not a model-size study. According to a search snippet it splits proteins by Neff/L; that detail is not in the abstract and was not verified in the full text.

**Bottom line:** the descriptive finding "the optimal pLM size shrinks as homolog coverage grows" is close to being implied by Hou et al. What I did not find is an analytical model that derives that shift.

### Sources searched and every query run

**A. Web search engine (13 standard + 6 extended/targeted queries)**
| # | Query | Result |
|---|---|---|
| 1 | inverse scaling protein language model fitness | Hou; Spinner; Catrina (Reverse Distillation) |
| 2 | toy model inverse scaling protein language model | no toy/analytical model |
| 3 | why larger protein language models worse zero-shot DMS | Hou; Notin blog; Ravuri & Lawrence |
| 4 | capacity likelihood fitness tradeoff theorem protein | nothing relevant (biophysics only) |
| 5 | optimal model size MSA depth protein language model | no rule for optimal size vs depth; Spinner closest |
| 6 | analytical model peak model size fitness prediction | nothing relevant (population genetics only) |
| 7 | phylogenetic bias likelihood protein language model theory | Ding & Steinhardt; Pugh; Gordon |
| 8 | arxiv 2602.01845 protein language model | Proust (not relevant) |
| 9 | arxiv 2510.07286 protein language model scaling | not identified by search (identified later via citation crawl: EvoIF) |
| 10 | solvable model protein language model likelihood fitness non-monotonic model size (extended) | Hou only |
| 11 | theory why protein language model zero-shot variant effect prediction peaks at intermediate model size (extended) | Pugh; Nambiar et al. (epistasis) |
| 12 | openreview MLSB protein language model scaling fitness prediction decline larger models | Hou; Li et al. (transfer) |
| 13 | statistical physics Potts model memorization protein language model capacity fitness prediction | nothing on size scaling |
| 14 | site:openreview.net protein language model scaling zero-shot fitness larger models worse MLSB OR GEM OR GenBio 2026 (extended) | GEM 2024/2025 papers; no 2026 workshop hit |
| 15 | "protein language model" optimal model size depends on number of homologs evolutionary depth inverted U zero-shot fitness 2026 (extended) | PoET (low-homolog families); E1; no peak-vs-covariate model |
| 16 | Google Scholar "inverse scaling" "protein language models" fitness theoretical explanation model capacity overfitting phylogeny (extended) | Hou; Gordon (MLSB 2024 PDF); EvoIF |
| 17 | "Pseudoperplexity Probes Memorization in Protein Language Models" bioRxiv 2026 | ProtT5 memorization probe (not relevant to the peak) |
| 18 | "Modeling Protein Evolution with Generative Models…" arXiv 2606.29529 | DCA review (not relevant) |

**B. arXiv API (`export.arxiv.org`, field-restricted boolean queries)**
| Query | Hits |
|---|---|
| `all:"inverse scaling" AND all:protein` | 0 |
| `abs:"protein language model" AND abs:"model size" AND abs:fitness` | 2 (ProGen2; Structure-Aligned PLM) |
| `abs:"protein language model" AND abs:scaling AND abs:"zero-shot" AND abs:(theory OR theoretical OR analytical OR toy OR solvable)` | 0 |
| `abs:"protein language model" AND abs:"toy model"` | 0 |
| `abs:"protein language model" AND abs:likelihood AND abs:fitness AND abs:(non-monotonic OR "inverted U" OR "U-shaped" OR peak)` | 0 |
| `abs:"protein language model" AND abs:(MSA depth OR "number of homologs" OR Neff) AND abs:scaling` | 9, none relevant (e.g. recAMPLIFY, Curse of Depth, PoET) |
| `abs:"variant effect" AND abs:scaling AND abs:(theory OR analytical OR solvable)` | 0 |
| `abs:"protein" AND abs:"language model" AND abs:"phylogen" AND abs:(theory OR analytical OR "toy model")` | 0 |

**C. OpenReview API (v1 + v2 `notes/search`)** — terms: "inverse scaling protein language model"; "protein language model scaling fitness prediction"; "protein language model model size zero-shot fitness theory"; "likelihood fitness protein language model size"; "toy model protein language model fitness"; "MSA depth protein language model scaling". The relevant hits were all already known: Gordon (ICLR 2025), Pugh (NeurIPS 2025), "Exploring zero-shot structure-based protein fitness prediction" (GEM), and NeurIPS 2026 "Structure-Prompted Multimodal pLM for Preference-Aligned Fitness Prediction" (a method paper). **Limitation:** many v2 results came back with empty content, likely non-public or under-review notes such as ICLR 2027 submissions. I could not read their titles.

**D. GitHub repository search API** — "protein language model inverse scaling" (0), "protein language model scaling fitness" (0), "plm scaling proteingym" (0), "toy model protein language model" (2: generic toy pLM sandboxes, not related to scaling), "protein language model model size zero-shot" (0).

**E. Semantic Scholar citation crawl** — I retrieved every citing paper of Hou 2026/preprint (20), Gordon 2024 (40), Pugh 2025 (13), Fournier/AMPLIFY (53) and ProGen2 (648): 719 unique papers. I screened them by title, then by abstract with a regex requiring (size/scaling terms) AND (theory/mechanism terms) AND (fitness terms). The 11 abstract-flagged papers are all off-target (method or benchmark papers). 90 papers had no abstract and were screened by title only. Weinstein 2022 citations: Semantic Scholar refused these requests (HTTP 429), so I retrieved them from OpenAlex instead: 36 citing papers, all screened by title and abstract. Nothing models the model-size peak. The closest off-target papers are PoET, the EVEREST viral VEP benchmark, and Phyla ("Evolutionary reasoning does not arise…"). Raw list: `results/lit/weinstein2022_citing_openalex.json`.

**F. Full texts read for the closest candidates:** Hou et al. (PMC XML), Gordon et al. (MLSB 2024 PDF), Pugh et al. (bioRxiv v2 PDF). I also read abstracts for EvoIF, Spinner, Catrina, recAMPLIFY, Curse-of-Depth, Woolley et al., Whitfield et al., Nambiar et al. and Plaikner et al.

**Not covered:** Google Scholar itself (no API, and automated access is blocked by CAPTCHA, so I used web-search proxies instead); bioRxiv native full-text search (its API has no keyword search); OpenReview notes that are not public; workshop proceedings that are not indexed (e.g. MLSB 2026 or GenBio@ICML 2026 papers posted only on workshop sites).

### Relevant hits
| Paper | Venue / date | Link | What it actually does |
|---|---|---|---|
| Hou, Liu, Zafar, Shen — Understanding LM scaling for protein fitness prediction | bioRxiv 2025.04.25.650688 (2025); Nat. Comput. Sci. 6:778 (2026) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12330683/ | Empirical: performance is bell-shaped in wild-type likelihood, peaking at NLL ≈ 1.2. Bigger models and more homologs both raise likelihood. No analytical model. |
| Pugh, Nuñez-Valencia, Dias, Frazer — From Likelihood to Fitness | NeurIPS 2025 | https://www.biorxiv.org/content/10.1101/2025.05.20.655154v2.full | LFB homolog-averaging estimator. A 1-D OU-tree model shows a variance reduction; the link to capacity is only hypothesised. |
| Gordon, Lu, Abbeel — pLM Fitness Is a Matter of Preference | ICLR 2025 (MLSB 2024) | https://openreview.net/forum?id=UvPdpa4LuV | Wild-type PLL predicts zero-shot success; influence of homologs follows a power law; theorem is about PLL computation only. |
| Weinstein, Amin, Frazer, Marks — Non-identifiability & Blessings of Misspecification | NeurIPS 2022 | (known) | Asymptotic argument that well-specified density models fail to recover fitness. Source of the OU-tree model. |
| Spinner, DeBenedictis, Hudson — Scaling and Data Saturation in pLMs | arXiv 2507.22210 (Jul 2025) | https://arxiv.org/abs/2507.22210 | Data-scaling (UniRef 2011–2024 snapshots); non-monotonic gains with data. |
| Catrina, Bepler, Sledzieski, Singh — Reverse Distillation | ICLR 2026; arXiv 2603.07710 | https://arxiv.org/abs/2603.07710 | Nested embeddings so that larger ESM-2 models consistently beat smaller ones. Gives an intuition (capacity-limited models encode shared features), not a model. |
| Fan et al. — Evolutionary Profiles for Protein Fitness Prediction (EvoIF) | arXiv 2510.07286; Bioinformatics 2026 | https://arxiv.org/abs/2510.07286 | Interprets MLM as inverse RL (a conceptual framing). Lightweight model; not about size scaling. |
| Nambiar, Littlefield, Cuellar, Khorana, Maslov — PLMs capture epistasis zero-shot | bioRxiv 2025.09.14.676130 (Sep 2025) | https://www.biorxiv.org/content/10.1101/2025.09.14.676130v1 | Epistasis probe. According to a search snippet it notes a rise to about 650M then a plateau; no model. |
| Woolley, Feller, Ellington, Wilke — Overestimating zero-shot fitness prediction | bioRxiv 10.64898/2026.06.04.730121 (Jun 2026) | via DOI | Benchmark critique: aggregate scores hide per-protein variability. No size theory. |
| Whitfield … Fournier — Concept acquisition in pLM families | bioRxiv 10.64898/2026.07.20.739599 (Jul 2026) | via DOI | Interpretability; finds data and compute matter more than parameters for concept emergence. |
| Ding & Steinhardt — pLMs biased by unequal sequence sampling | bioRxiv 2024.03.07.584001 | https://www.biorxiv.org/content/10.1101/2024.03.07.584001 | Species bias in likelihood across ESM-2/ProGen2 sizes. |
| Spinner/Catrina-adjacent: compute-optimal pLMs (arXiv 2406.07249, 2411.02142); recAMPLIFY (arXiv 2610.26747); Ravuri & Lawrence dropout (arXiv 2506.14793) | — | — | Related scaling or method work; no peak model. |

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
1. **Task 1 coverage gaps:**
   - Google Scholar could not be queried directly (no API, and automated access triggers a CAPTCHA), so I used web-search proxies instead.
   - bioRxiv has no keyword-search API.
   - Some OpenReview search results were notes with no readable content (likely under-review or non-public submissions).
   - Workshop papers posted only on workshop websites (MLSB/GEM/GenBio 2026) may not be indexed by any of the sources I used.
   - For non-arXiv citing papers I read abstracts, and full texts only for Hou, Gordon and Pugh. I did not re-read the full text of Weinstein 2022.
2. The ProGen2 "peak at base" premise does not hold on ProteinGym v1.3 aggregates. Base peaks only within the Human taxon.
3. The README size (4.4 GB) differs from the served file (1.9 GB). The file count (217) and the columns are as expected.
4. The analysis Python environment is a venv in a temporary scratchpad. To re-run, install pandas, scipy, numpy and matplotlib.
5. The ESM-2 depth effect is co-correlated with sequence length (ρ = +0.18 for the 15B−650M contrast vs log seq_len), and the two have not been disentangled. The per-quartile curves have overlapping per-model CIs; the separation shows up in the paired peak−15B contrasts and in the Q4−Q1 peak-index bootstrap.
6. Plots checked visually on 2026-11-26 (ESM2_aggregate, ESM2_by_Neff_L_quartile, ProGen2_by_taxon): they render correctly and match the tables.

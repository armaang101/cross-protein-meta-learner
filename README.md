# Cross-Protein Meta-Learners Outperform Model Scaling in Zero-Shot Variant Prediction

Code, results and paper for Armaan Goyal's IMLO 2026 submission (The Bolles School).

**Question.** On ProteinGym, does blending the zero-shot scores of many protein models, with a learner trained on *other proteins*, beat the best single model?

**Answer.** Yes. CPML (Cross-Protein Meta-Learner, a histogram gradient-boosted-tree blend of 95 zero-shot models, script 28 "A3") reaches mean per-assay Spearman 0.6266 against 0.5349 for the best single model (VenusREM), a gain of +0.0917 (95% CI +0.0806 to +0.1033). On a split that holds out whole studies the gain is +0.0824 (0.5956 vs 0.5131). Data: 216 of ProteinGym v1.3's 217 DMS assays (SPG1_STRSG_Olson_2014 dropped, Neff/L = 0) and 95 of its models.

## Layout

| path | what |
|---|---|
| `paper/IMLO_draft_formatted_v12.docx` | the manuscript |
| `scripts/00-27` | the scaling, shared-error and few-label experiments (earlier stages) |
| `scripts/28-30` | CPML: UniProt-grouped nested CV, ridge baselines A1/A2, boosted blend A3, ladder and theory-weight checks |
| `scripts/31-33` | blend moments and reference-protein law |
| `scripts/34-39` | post-hoc disorder follow-up (metapredict) and its figures |
| `imlo_stack/`, `tests/`, `examples/`, `tools/` | the few-label ridge stacker (B2) with tests; `regions.py` is the newer addition |
| `results/` | every small CSV, log and report the paper's numbers come from (large `.npz`/`.pkl` caches excluded) |
| `reports/` | the written experiment reports (`CROSSPROT_REPORT.md` etc.) |
| `raw/` | ProteinGym's assay table and DMS-level Spearman table only |

## Reproducing

The 95-model score matrix (`zero_shot_substitutions_scores.zip`, ProteinGym v1.3) is large and is **not** in this repo. Download it from proteingym.org and place it in `raw/`, together with the DMS assay files the scripts read. Results were produced with Python 3.13.5 on Windows 11; see `requirements.txt` (scripts 35-38 also need scikit-learn, and 35 needs torch and metapredict).

```
python scripts/28_crossprot_stack.py <repo_dir> prep      # then: inner | test | fewshot | report
python scripts/29_crossprot_v3.py <repo_dir>
python scripts/30_crossprot_v4.py <repo_dir>
```

Every script takes the repo directory as its first argument and writes to `results/<name>/`. Scripts import earlier ones read-only, so keep the layout as is. The stacker and its synthetic tests run with no data:

```
python -m unittest discover -s tests -v
python examples/synthetic_example.py
```

## Caveats

- Plain per-assay mean on 216 assays everywhere, except the ESM2 aggregate figures in the paper's introduction, which are ProteinGym's official aggregation on 217.
- The disorder follow-up (scripts 34-39) uses *predicted* disorder, was chosen post hoc, and failed its pre-registered bar (+0.0015, CI -0.0002 to +0.0035, bar +0.005).
- The few-label stacker (`imlo_stack`) is not compared with published few-shot methods (FSFP, Metalic, PRIMO, PsiFit, Kermut).

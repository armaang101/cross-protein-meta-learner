# Comp-bio add-on: floppy vs folded sites (study notes, not report text)

Run Saturday Dec 5. The idea came from seeing TDP-43 as the headline blend's worst loss, so it is a
**follow-up chosen after looking**. Say that if you use it.

## What was done
- Every mutated site was classed **floppy** (predicted disordered, score >= 0.5) or **folded**, from sequence alone
  (metapredict 3.1.1). No lab measurements go into the label.
- Wild-type letters matched the sequence at 913,317 of 913,317 mutated positions.
- 66,089 of 611,844 scored variants (10.8%) are at floppy sites. 24 of 216 experiments are at least 30% floppy.
  83 experiments have at least 30 variants of each kind.
- Everything is scored on the same rows (at most 5,000 per experiment). The rerun headline blend gives .6260;
  the original, scored on all rows, gave .6266.

## Scorecard (bars written before the results; see PREREG.md, PREREG_ADDENDUM.md, FREEZE.txt)
| test | change in mean Spearman | 95% interval | bar | result |
|---|---|---|---|---|
| headline blend + floppy labels | +.0015 | -.0002 to +.0035 | at least +.005, interval above 0 | **FAIL** |
| same, compared with fake labels | +.0010 | -.0005 to +.0027 | interval above 0 | **FAIL** |
| linear blend + floppy labels | +.0002 | -.0002 to +.0007 | secondary | nothing |
| few-label tool (48 labels) + floppy labels | +.0016 | +.0007 to +.0025 | at least +.005 | **FAIL** |
| same, compared with fake labels | +.0001 | -.0010 to +.0012 | interval above 0 | **FAIL** |

"Fake labels" = the same columns read from a different protein.

TDP-43: headline blend .30, with labels .38, **with fake labels .36**, best single model .60. This is not a rescue.

## What did hold (description, no pass bar)
Same experiment, Spearman at folded sites vs floppy sites, 83 experiments:

| scorer | folded | floppy | folded, matched | floppy, matched | matched drop (95% interval) |
|---|---|---|---|---|---|
| VenusREM | .49 | .27 | .35 | .27 | .079 (.036 to .121) |
| plain average of 95 | .51 | .29 | .36 | .30 | .068 (.026 to .107) |
| headline blend | .58 | .34 | .43 | .35 | .089 (.048 to .129) |

- "Matched" = inside each experiment, both groups subsampled to the same distribution of lab scores
  (median 281 variants per group). This check was added **after** seeing the raw gap.
- The lab-score spread at floppy sites is 0.79 times that at folded sites (median).
- Few-label tool with 48 labels, raw only (not matched): .58 folded, .32 floppy.

## What you can and cannot say
Can: classifying disorder did not improve the blend or the few-label tool; accuracy was lower at floppy sites,
and a smaller gap remained after matching lab scores; the tool can now attach a caution column.

Cannot: that you found that predictors struggle on disordered regions (already reported, see below);
that the labels fix TDP-43; that the whole .58 vs .34 gap is biology; that disorder was measured (it is predicted).

## Hints, so you can explain the null yourself
1. The blend already sees structure-based models. What could a disorder label add that 95 scores do not carry?
2. Spearman ranks variants inside one experiment. What can a column that is the same for every variant do there?
3. In your tool, fake labels helped as much as real ones. What do the two sets of columns have in common?
4. If one group of variants has lab scores that are all nearly equal, what happens to any ranking score?

## Papers (open each before citing)
- Emenecker, Griffith, Holehouse 2021, Biophys J, doi 10.1016/j.bpj.2021.08.039 (metapredict). You used 3.1.1,
  whose network is newer than that paper: check the metapredict page for how to cite version 3.
- Sharma and Gitter, "Exploring zero-shot structure-based protein fitness prediction", arXiv 2504.16886:
  lower performance in disordered regions on ProteinGym.
- Luppino et al. 2025, BMC Genomics, doi 10.1186/s12864-025-11534-9 (disordered regions, variant predictors).
- Fawzy and Marsh 2025, PLoS Comput Biol, doi 10.1371/journal.pcbi.1013400 (same theme, human variants).
- Kyte and Doolittle 1982, J Mol Biol (hydrophobicity scale). From memory: verify.

## AI-use note (facts to list)
Claude (AI) chose disorder as the classification at your request for a protein classification, wrote scripts 34-38
and `imlo_stack/regions.py`, ran them, made the figure and wrote these notes. You must be able to explain it.

## Rerun (from the project folder)
    python scripts/34_compbio_prep.py . <scratch_dir> 100000
    python scripts/35_compbio_disorder.py results/compbio/_cache results/compbio/profiles.npz     # needs torch, metapredict
    python scripts/36_compbio_blend.py results/compbio/_cache results/compbio/profiles.npz results/compbio fit
    python scripts/36_compbio_blend.py results/compbio/_cache results/compbio/profiles.npz results/compbio linear
    python scripts/36_compbio_blend.py results/compbio/_cache results/compbio/profiles.npz results/compbio report
    python scripts/37_compbio_fewshot.py results/compbio/_cache results/compbio/profiles.npz results/compbio
    python scripts/38_compbio_matched_figure.py results/compbio/_cache results/compbio/profiles.npz results/compbio plots/compbio/floppy_vs_folded.png

Script 36 `fit` saves its predictions in results/compbio (not copied to your folder; rerunning takes about 20 minutes
on a 2-core machine). Versions for scripts 35-38: Python 3.13, metapredict 3.1.1, torch 2.15.0 (CPU),
scikit-learn 1.9.1, numpy 2.5.3. Script 34 ran on Python 3.10, numpy 2.2.6, scipy 1.15.3.

**Not yet in your submission zip:** scripts 28-38 and `imlo_stack/regions.py`.

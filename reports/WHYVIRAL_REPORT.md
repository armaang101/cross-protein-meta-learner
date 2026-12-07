# What drives the viral effect? (ESM-2, g = ρ(15B) − ρ(650M))

**Setup**
- Data: 216 assays, 31 of them viral.
- Bootstrap: 2,000 assay resamples, seed 0. Held-out MAE uses 5-fold CV on the v2 folds.
- Script: `scripts/09_whyviral.py`.
- Reproducibility: run twice; all 11 CSVs in `results/whyviral/` are byte-identical.
- Reference result carried forward: once depth is controlled, viral adds +0.092 [+0.045, +0.145] to g.

## 1. Alternative depth measures

| depth measure x | coefficient on x alone | adj R² (x alone) | viral coefficient with x | adj R² (x + viral) | held-out MAE (x alone) |
|---|---|---|---|---|---|
| log10 MSA_num_seqs | −0.019 [−0.035, −0.004] | 0.016 | +0.094 [+0.043, +0.150] | 0.104 | 0.0779 [0.068, 0.088] |
| log10 MSA_N_eff | −0.022 [−0.038, −0.008] | 0.030 | +0.097 [+0.048, +0.150] | 0.126 | 0.0784 [0.069, 0.089] |
| log10 MSA_Neff_L | −0.021 [−0.035, −0.010] | 0.045 | +0.092 [+0.045, +0.145] | **0.130** | 0.0777 [0.068, 0.088] |
| log10 (num_seqs / N_eff) | +0.035 [−0.012, +0.089] | 0.013 | +0.101 [+0.051, +0.147] | 0.115 | 0.0788 [0.069, 0.089] |
| viral indicator alone | n/a | **0.089** | +0.094 [+0.045, +0.149] | n/a | **0.0755** [0.067, 0.085] |

For reference, the intercept-only model has held-out MAE 0.0775 [0.068, 0.088]. Differences between all single-variable MAEs are within ±0.003, with CIs spanning 0 (`alt_depth_regressions.csv`).

**Verdict:**
- None of the four depth measures absorbs the viral coefficient: it stays between +0.092 and +0.101 in every model.
- The best single variable is the viral indicator itself, with adjusted R² of 0.089 against at most 0.045 for any depth measure.
- Out of sample, no single variable predicts g measurably better than a constant.

## 2. Selection type as a confounder

| taxon | Activity | Binding | Expression | Organismal fitness | Stability |
|---|---|---|---|---|---|
| Virus | 2 | 1 | 1 | **21** | 6 |
| all others | 41 | 11 | 17 | 56 | 60 |

**Mean g by selection type, split by viral status**

| selection type | mean g, all assays | viral | non-viral |
|---|---|---|---|
| Organismal fitness (77) | +0.010 [−0.017, +0.039] | **+0.109 [+0.049, +0.170]** (21) | −0.027 [−0.053, −0.004] |
| Stability (66) | −0.036 [−0.058, −0.013] | −0.057 [−0.100, −0.005] (6) | −0.034 [−0.057, −0.008] |
| Activity (43) | −0.020 [−0.045, +0.006] | +0.013 [−0.041, +0.068] (2) | −0.021 [−0.048, +0.007] |
| Binding (12) / Expression (18) | −0.018 [−0.075, +0.037] / −0.010 [−0.050, +0.031] | 1 viral assay each | −0.025 [−0.083, +0.034] / −0.014 [−0.053, +0.028] |

**Regression of g on depth + viral + selection-type dummies:** the viral coefficient is **+0.090 [+0.043, +0.141]**. Adding log10 seq_len gives +0.095 [+0.045, +0.153]. No selection-type dummy has a CI that excludes 0.

**Verdict:**
- Viral assays are concentrated in organismal fitness (21 of 31), but selection type does not explain the effect.
- Viral organismal-fitness assays gain +0.11, while non-viral organismal-fitness assays lose 0.03.
- The 6 viral stability assays (all small phage domains) behave like non-viral assays.

## 3. Within the 31 viral assays

| variable | Pearson r with g | Spearman ρ with g |
|---|---|---|
| log10 Neff_L | −0.39 [−0.65, −0.07] | −0.42 [−0.71, −0.06] |
| log10 seq_len | +0.32 [+0.07, +0.63] | +0.43 [+0.09, +0.70] |
| log10 MSA_num_seqs | +0.27 [−0.16, +0.59] | +0.18 [−0.21, +0.56] |

**Distribution of g among viral assays**
- 21 of 31 assays have g > 0. Mean +0.067 [+0.022, +0.115]; median +0.056 [+0.021, +0.083].
- **The top 3 assays supply 58% of the total gain:** R1AB_SARS2 +0.47, NRAM_I33A0 +0.41, PA_I34A1 +0.32.
- Without the top 3 the mean is +0.032 [−0.004, +0.080]; without the top 5 it is +0.019 [−0.016, +0.061]. The non-viral mean is −0.027.
- The 10 negative assays are mostly phage stability domains (Tsuboyama λ/P22/434/T7) and the AAV2 capsid (−0.15).
- The full list with names is in `viral_per_assay_g.csv`.

**Verdict:** the effect is not uniform.
- It is concentrated in long, shallow proteins from eukaryotic viruses measured by organismal fitness (SARS-CoV-2, influenza, dengue, HIV).
- A few large gains drive the mean. Without the top 3, the CI touches 0, but the trimmed means still sit above the non-viral mean.

## 4. All four taxa (one intercept per taxon plus a common depth slope)

Fitted line: g = a_taxon − 0.021 [−0.033, −0.009] × log10 Neff_L

| taxon | intercept a (g at Neff_L = 1) | raw mean g |
|---|---|---|
| Human (96) | −0.004 [−0.028, +0.020] | −0.026 [−0.046, −0.007] |
| Eukaryote (40) | +0.012 [−0.016, +0.042] | −0.016 [−0.043, +0.010] |
| Prokaryote (49) | +0.004 [−0.031, +0.037] | −0.036 [−0.065, −0.011] |
| **Virus (31)** | **+0.093 [+0.042, +0.148]** | +0.067 [+0.020, +0.120] |

**Pairwise differences:**
- Virus − Human: +0.097 [+0.048, +0.151]
- Virus − Eukaryote: +0.081 [+0.029, +0.136]
- Virus − Prokaryote: +0.089 [+0.038, +0.145]
- All three non-viral pairs fall within ±0.016, with CIs spanning 0.

The ordering is the same with any of the four depth measures (`taxon_pairwise.csv`).

**Verdict:** Virus stands apart from every other taxon. Human, Eukaryote and Prokaryote are indistinguishable from each other.

The figure (`plots/whyviral/gain_by_taxon.png`) was checked against this table. It shows a slope of −0.021, the Virus line at +0.093, and the other three lines at about 0 when Neff_L = 1.

## 5. ProGen2: xlarge (6.4B) − base (764M)

| gain | viral | non-viral | viral − non-viral | correlation with log10 Neff_L | viral coefficient given depth |
|---|---|---|---|---|---|
| ESM-2 15B − 650M | +0.067 [+0.020, +0.120] | −0.027 [−0.039, −0.013] | +0.094 [+0.045, +0.149] | −0.22 [−0.34, −0.11] | +0.092 [+0.045, +0.145] |
| ProGen2 xlarge − base | +0.084 [+0.039, +0.135] | +0.005 [−0.013, +0.025] | **+0.079 [+0.030, +0.134]** | +0.09 [−0.06, +0.24] | +0.080 [+0.030, +0.135] |

Across assays, the ESM-2 gain and the ProGen2 gain correlate at only r = 0.07 [−0.07, +0.21].

**Verdict:** ProGen2 shows a viral advantage of similar size (+0.08), but with no depth trend. The viral assays that gain most also differ between the two families (for example, NCAP_I34A1 gains +0.24 on ProGen2 but +0.08 on ESM-2).

## Blockers

- **Training-set composition was never measured.** How much of each protein's family ESM-2 (UniRef50/90) or ProGen2 actually saw in training was not computed. Every depth variable here (num_seqs, N_eff, Neff_L, redundancy) comes from the ProteinGym MSA, which measures natural diversity, not training exposure. So the representation hypothesis is neither confirmed nor ruled out.
- **Small sample.** There are 31 viral assays, and the mean is sensitive to the top 3. Viral host (eukaryotic virus vs phage) is not a column in the data; that split was read off assay names and not tested formally.
- **Not tested:** assay noise and reliability, mutation-depth coverage, and multiple-testing correction across the many regressions here.

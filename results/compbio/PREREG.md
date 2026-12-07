# Comp-bio add-on: does classifying the mutated site help the cross-protein blend?
Written before any disorder prediction was computed or compared with any score.

## Honest status
The idea came from looking at held-out results: A3's worst loss is TADBP (TDP-43), whose mutated
region is widely described as disordered. So this is a follow-up chosen AFTER seeing the 216 assays,
not an independent confirmation. Report it that way.

## Classification (from sequence only; no lab labels used)
- Per residue of each target sequence: metapredict disorder score and metapredict predicted pLDDT.
- A site is "floppy" if disorder >= 0.5, otherwise "folded". Multi-mutants: mean over mutated sites.

## Added features (BIO, 5 of them)
1. disorder score at the mutated site
2. predicted pLDDT at the mutated site
3. fraction of the protein's residues that are floppy
4. mean Kyte-Doolittle hydrophobicity in a 19-residue window around the site
5. membrane flag: the sequence has any 19-residue window with mean Kyte-Doolittle > 1.6

## Compared
- A3: the headline model, rerun in the same environment, same UniProt-grouped 5 folds, same
  fold-chosen hyperparameters as the original (not re-tuned).
- A3+BIO: A3 plus the 5 features.
- A3+SHUF: A3 plus the same 5 features taken from a different protein (fixed random pairing,
  mapped by relative position). Controls for "any 5 extra columns".

## Pass bars (both needed to say "classifying the protein helps")
P1. mean per-assay Spearman, (A3+BIO) - A3 >= +0.005 AND 95% CI above 0.
P2. (A3+BIO) - (A3+SHUF): 95% CI above 0.
CI: bootstrap over UniProt proteins, B = 2000, seed 0.

## Secondary (reported, cannot rescue a failed bar)
- Same differences on "floppy assays" (>= 30% of scored variants at floppy sites), with and without TADBP.
- Linear check: ridge on [1, z] vs ridge on [1, z, floppy, z*floppy]; penalties picked by inner folds.

## Description only (no pass/fail)
- In assays with >= 30 variants at floppy and >= 30 at folded sites: Spearman within each group,
  for VenusREM, A3 and each model family.

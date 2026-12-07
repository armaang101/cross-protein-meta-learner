# Addendum: the same classification passed through the deliverable (few-label stacker, B2)
Written after the linear cross-protein check (no gain) and 2 of 5 folds of the A3 comparison were seen,
and before any few-label result with these features was computed.

Idea: a cross-protein blend cannot learn how tolerant floppy spots are in a NEW experiment, but a stacker
that sees a few lab measurements from that experiment can.

- B2: ridge on the 95 z-scores, lambda = 100, k labeled variants, random labeled sets, 20 draws per assay,
  Spearman on the unlabeled variants (script 28's capped rows). Same draws for every condition.
- B2+BIO: 3 extra columns that vary within a protein: site disorder, site pLDDT, 19-residue hydrophobicity.
  Each z-scored within the assay (constant column -> zeros).
- B2+SHUF: the same 3 columns read from a different protein at the same relative positions.
  (Also a function of position, so it controls for "any smooth position signal".)

Bars at k = 48 (both needed):
Q1. (B2+BIO) - B2 >= +0.005 and 95% CI above 0.
Q2. (B2+BIO) - (B2+SHUF): 95% CI above 0.
k = 24 and 96 are secondary. CI: bootstrap over UniProt proteins, B = 2000, seed 0.
Description only: held-out Spearman at floppy vs folded sites for B2 (k = 48).

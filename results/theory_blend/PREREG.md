# PRE-REGISTRATION: reference-protein law for the cross-protein blend
Written before any quantity below was computed. (Aggregate results of earlier project runs
were already known; the learning curve in number of training proteins was never computed.)

## Question
How does held-out accuracy of a linear blend depend on the number n of reference (training)
proteins, and can a small pilot of proteins predict it?

## Data objects
assay i: z = per-assay z-scores of 95 models; t = Blom normal scores of DMS_score, standardised.
C_i = corr matrix of z (95x95); b_i = corr(z, t) (95). Unit u = UniProt ID (186 units).
Ridge blend on unit set S:  w_S = (sum G_u / sum m_u + lam I)^-1 (sum h_u / sum m_u),
G_u = sum of C_i, h_u = sum of b_i, m_u = number of assays.   Primary lam = 0.1.
Primary metric r_N(w, i) = w.b_i / sqrt(w' C_i w).  Secondary: Spearman on a fixed random
subsample of <= 1500 variants per assay.

## Theory T1 (primary; computed from pilot units only, size m)
For each pilot unit u: w_-u (leave unit u out). For pilot assays j in u:
 num_j = w_-u . b_j ; den_j = w_-u' C_j w_-u
 r_LOO = mean_j num_j/sqrt(den_j) ; D = mean_j den_j
Jackknife weight wobble: d_v = w_-v - mean_v w_-v ;  K = mean_j (m-1) * sum_v d_v' C_j d_v
 r_hat(n) = r_LOO * sqrt( D / max(D - K*(1/(m-1) - 1/n), 0.2*D) )
(equivalently r_inf / sqrt(1 + kappa/n)).

## Lockbox
Sorted unique UniProt IDs permuted with numpy default_rng(2026); first 62 = LOCKBOX, other 124 = DEV.
All building and revising happens on DEV. LOCKBOX is scored once, with the formula frozen.

## DEV protocol
200 repetitions: shuffle DEV units; test = 34 units; pool = other 90; pilot = first 30 of pool.
n in {10,20,30,50,90}. Training set: first n of pool (for n<=30 these are pilot units).
Prediction uses pilot units only. Actual = mean r_N over test assays.

## Pass bars (fixed now)
S0 pipeline sanity: VenusREM Spearman within .005 of .5349; plain average within .005 of .5220;
   A1-style 5 protein folds (existing folds) within .008 of .599.
G1 level and shape: |mean r_hat(n) - mean actual r(n)| <= 0.010 at every n.
G2 forecast of the gain D = r(90) - r(30): |mean D_hat - mean D| <= 0.25 * mean D, AND mean
   absolute error of D_hat below both baselines: (flat) D_hat = 0; (curve fit) fit r = a - c/k to
   the pilot's own inner learning curve k in {8,12,16,20,24}, 20 draws each.
G3 Spearman: r_hat_S(n) = r_hat(n) + (pilot LOO Spearman - r_LOO);
   |mean r_hat_S(n) - mean actual Spearman(n)| <= 0.012 at every n.
G4 theory picks the ridge penalty: lam in {.01,.03,.1,.3,1}; pick argmax r_hat_lam(n) per rep.
   Regret against the best fixed lam (by mean actual) <= 0.007 at every n.

## LOCKBOX protocol (once)
200 reps: pilot = 30 random DEV units, pool = all 124 DEV units (pilot first), test = 62 LOCKBOX units.
n in {10,20,30,60,124}. One fixed test set, so level is anchored at n=30:
L1: |mean[r_hat(n)-r_hat(30)] - mean[r(n)-r(30)]| <= 0.010 at every n.
L2: gain 30 -> 124 predicted within 25% of actual.

## Rules
Every variant tried is logged, pass or fail. At most 5 variants on DEV. Variants after the first
are post hoc and labelled so. Bars do not move.

Timestamp (UTC): 2026-12-06T00:37:43

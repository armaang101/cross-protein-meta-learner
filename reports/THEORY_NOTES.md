# Theory notes: how many reference proteins does the blend need?

Study notes for Armaan. **Not paper text.** Claude proposed, coded and tested this theory on Dec 5.
IMLO allows AI for coding, research and learning, but "the reasoning and conclusions must be in your
own words" and you must be able to explain every part. If you can't derive section 3 yourself, leave it out.
If you use it, say in the AI-use note that Claude proposed, coded and tested it.

## 1. Verdict

- It mostly holds. A pilot of 30 proteins forecasts the blend's accuracy with more reference proteins.
- It is consistently **optimistic about the gain**: about 1.1x to 1.4x too high in the normal tests.
- It **fails** when one lab study dominates the data (one group holds 64 of 216 experiments).
- The effects are small: going from 30 to all reference proteins buys about 0.006.

## 2. The idea in plain words

You have 95 judges (models). You decide how much to trust each by watching them judge n past cases
(reference proteins). With few cases your trust scores are jittery. The jitter adds **spread** to the
blended score without adding **signal**, and a correlation is signal divided by spread. So accuracy is
dragged down, and the drag fades like 1/n.

For one test protein, with z-scored model scores ($C$ = model-to-model correlations, $b$ = each
model's correlation with the lab measurements, after converting measurements to normal scores):

$$r(w)=\frac{w\cdot b}{\sqrt{w^{\top}Cw}}$$

The forecast:

$$r(n)\approx\frac{r_\infty}{\sqrt{1+\kappa/n}}$$

From a pilot of $m$ proteins ($w_{-u}$ = weights fitted without protein $u$, $d_u=w_{-u}-\text{mean}$):

$$D=\text{avg}\;w_{-u}^{\top}Cw_{-u},\qquad K=(m-1)\sum_u d_u^{\top}\bar C d_u$$

$$\hat r(n)=r_{\text{LOO}}\sqrt{\frac{D}{D-K\left(\frac{1}{m-1}-\frac1n\right)}}$$

$r_{\text{LOO}}$ = average accuracy on the left-out pilot protein. Blend: ridge, penalty 0.1.

## 3. Derive it yourself (hints only)

1. Each column of $z$ has variance 1. What is $\mathrm{Var}(w\cdot z)$? What is $\mathrm{Cov}(w\cdot z,\,t)$ when
   $t$ also has variance 1? You should land on $r(w)$.
2. Write the learned weights as $w=w_\infty+e$, with $e$ the noise from using only $n$ proteins.
   If proteins are independent draws, how does $\mathrm{Cov}(e)$ of an average shrink with $n$?
3. Put $w_\infty+e$ into the top and the bottom of $r(w)$ and average over $e$. One of them is linear
   in $e$ and one is quadratic. Which one keeps an extra term? What shape does $r(n)$ take?
4. You never see $e$. The jackknife says: the variance of an $m$-protein fit is about
   $\frac{m-1}{m}\sum_u d_ud_u^{\top}$. If that variance is also $V/m$, what is $V$? Compare with $K$.
5. Your pilot measures $D$ at size $m-1$. What is the bottom of $r$ at size $\infty$? At size $n$?
   Take the ratio. That is the formula.

Check yourself: which step used "proteins are interchangeable draws"? That is the step the big lab study breaks.

## 4. Scorecard

"Gain ratio" = predicted gain divided by real gain. 1.00 is perfect. Pre-set band: 0.75 to 1.25.
"Level error" = largest gap between predicted and real accuracy. Pre-set bar on development proteins: 0.010.

| test | when the rules were set | level error | gain ratio | result |
|---|---|---|---|---|
| Simulation where the assumptions are true | check of the maths | 0.003 | 1.07 | works |
| 124 development proteins (30 → 90) | before computing | 0.005 | 1.20 | pass, all four bars |
| 62 locked-away proteins (30 → 124) | before computing, run once | 0.020 | 1.26 | change-from-30 bar passed (0.006 ≤ 0.010); **gain bar missed** |
| Lab-study groups as units (30 → 77) | added later, formula unchanged | 0.015 | 3.37 | **fail** |
| Same, 64-experiment group removed | diagnosis after the failure | 0.006 | 1.30 | level fine, gain high |
| Same, every group gets one vote | fix chosen after the failure | 0.004 | 1.30 | level fine, gain high |
| Development, bias-corrected jackknife | tried after results | 0.004 | 1.11 | better, but exploratory |

- Four development bars: level 0.005 (≤ 0.010); gain within 20% (≤ 25%) and smaller error than guessing
  "no change" or fitting a curve to the pilot; Spearman 0.006 (≤ 0.012); penalty choice loses ≤ 0.0005 (≤ 0.007).
- Level error on locked-away proteins was not a pre-set bar. The pilot comes from other proteins, so the
  formula forecasts the **change** with n better than the absolute accuracy on a new set.
- Choosing the ridge penalty with the formula works on the locked-away proteins too (loses at most 0.0025),
  but just fixing it at 0.3 loses at most 0.0006 (development) and 0.0035 (locked away). Do not sell it.
- In every row the predicted gain was above the real gain. Observed, not proven; the rows share data.

## 5. The practical number

On the 68 locked-away experiments (Spearman):

| | accuracy |
|---|---|
| best single model (VenusREM) | 0.534 |
| linear blend, 10 reference proteins | 0.585 |
| linear blend, 30 | 0.599 |
| linear blend, 124 | 0.605 |

Ten proteins give about 72% of the gain that 124 give. All 200 random sets of 10 beat VenusREM (on $r$).
VenusREM was picked as best using all the data, which favours it.

## 6. A thought from another angle: one equation, your whole story

$r(w)=w\cdot b/\sqrt{w^{\top}Cw}$ sits under all three of your beats.

- **Equal weights.** With many similar models this tends to (single-model accuracy) / $\sqrt{\text{model-to-model correlation}}$.
  Your shared-error run: single 0.407, residual correlation 0.532 (raw correlation works out to 0.61),
  ceiling 0.521, plain average of 95 observed 0.522. Averaging cannot get past shared mistakes.
  Checked again on the $r$ used here: single 0.386, model-to-model correlation 0.577, formula 0.508,
  measured 0.505. This formula is classical too.
- **Learned weights.** Choosing $w$ using other proteins' $b$ and $C$ can go above that ceiling.
- **Learned from only n proteins.** Divide by about $\sqrt{1+\kappa/n}$.

## 7. What you can and cannot claim

Can:
- "A simple 1/n formula, estimated from 30 proteins, forecast the direction and rough size of the gain from
  more reference proteins; it ran optimistic, and failed when one study dominated."
  (Say it your way.)
- Few reference proteins already beat the best single model on these data.

Cannot:
- That the maths is new. It is the jackknife plus a 1/n variance argument. Efron and Stein (1981,
  Annals of Statistics 9(3):586-596) show the jackknife variance tends to run high. Similar 1/n accuracy laws
  exist in genetics (Daetwyler et al. 2008, PLoS ONE 3(10):e3395) and in portfolio estimation
  (Kan and Zhou 2007, JFQA 42(3):621-656). I did not get Daetwyler's equation as text; open both papers
  before citing them.
- That "you only need a few proteins" is new. Jagota et al. (2023) already trained their cross-protein
  model on 5 human proteins.
- Anything about your headline tree model (0.627). The formula covers the **linear** blend only.
- That the locked-away proteins were untouched by the project. They were new to this theory only.

## 8. Where it could sit in the report

- After the main result: "how many reference proteins did that take?" One figure.
- Feasibility: ask yourself what a lab could decide with a 30-protein pilot, and what it could not.
- Limitations: the 64-experiment study. Why does it break step 2 of your derivation?

## 9. Facts your figure caption needs

Panels a, b: means over 200 random choices of reference proteins (these overlap, so they are not 200
independent experiments). Accuracy = correlation with normal-scored measurements (not Spearman).
Development: 34 test proteins per repeat. Locked away: the same 62 proteins (68 experiments) every time.
Panel c: filled dots had pass bars written before computing; open dots were added afterwards.

## 10. Files

- `scripts/31_blend_moments.py` builds `results/theory_blend/moments.npz` from the raw scores.
- `scripts/32_reference_protein_law.py` reruns every row above into `results/theory_blend/rerun/`.
- `scripts/33_reference_protein_figure.py` draws the figure.
- `results/theory_blend/PREREG.md` pass bars written before computing; `FREEZE.txt` formula frozen before
  the locked-away proteins were scored; the other CSVs are the original runs.

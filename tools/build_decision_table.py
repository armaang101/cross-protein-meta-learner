"""Compile submission/decision_table.csv from EXISTING result CSVs only (no new statistics).

    python tools/build_decision_table.py [PROJECT_ROOT]

PROJECT_ROOT (default: $IMLO_PROTEINGYM_ROOT, else the folder containing this submission folder) must hold the
results/ tree written by scripts 25 and 26. Every value is copied from a cited CSV row. The only operations are a sign
flip (B0 - B2 -> B2 - B0, CI bounds swapped) and, at k = 24, one difference of two copied means (no CI exists).
"""
import os
import sys
from pathlib import Path

import pandas as pd

SUB = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("IMLO_PROTEINGYM_ROOT", SUB.parent))
rd = lambda rel: pd.read_csv(ROOT / rel, float_precision="round_trip")
METHOD = "B2: ridge on z-scored scores of all 95 models, Blom labels, lambda = 100 (imlo_stack.fit_predict)"
ZS = "VenusREM zero-shot (best single model on training folds; no labels)"
NOBLK = "blank: position-blocked splits were run only at k = 48 (script 26)"


def row(rel, **key):
    d = rd(rel); m = pd.Series(True, index=d.index)
    for c, v in key.items():
        m &= d[c] == v
    assert m.sum() == 1, (rel, key)
    j = int(m.idxmax())
    cite = f"{rel} line {j + 2} (" + ", ".join(f"{c}={v}" for c, v in key.items()) + ")"
    return d.loc[j], cite


def fmt(e, lo, hi, sign=""):
    return f"{e:{sign}.4f} [{lo:{sign}.4f}, {hi:{sign}.4f}]"


out = []
# k = 0
r, c = row("results/fewshot/learning_curve.csv", k=0, method="B0")
out.append(dict(k=0, split="random", recommended_method=ZS, n_assays=r.n_assays, mean_spearman=r.mean_spearman,
                mean_spearman_ci=fmt(r.mean_spearman, r.ci_lo, r.ci_hi), gain_over_VenusREM=0.0, gain_ci="0 (is the zero-shot best)",
                availability="", source=c, note="label-free alternatives are lower: spectral M1c 0.5267, family spectral M1d 0.5288 (same file, k=0)"))
out.append(dict(k=0, split="position-blocked", availability="blank: no labels at k = 0, so there is no labeled/held-out split; the random row applies"))
# k = 16, 48, 96 from the diversity run (B2 and B2 - B0 from one bootstrap)
for k in [16, 24, 48, 96]:
    if k == 24:
        r, c = row("results/fewshot/learning_curve.csv", k=24, method="B2"); r0, c0 = row("results/fewshot/learning_curve.csv", k=24, method="B0")
        _, cb = row("results/fewshot/breakeven.csv", k=24, comparison="M1c - B0"); rb2, cb2 = row("results/fewshot/breakeven.csv", k=24, comparison="M1c - B2")
        rb, _ = row("results/fewshot/breakeven.csv", k=24, comparison="M1c - B0")
        out.append(dict(k=24, split="random", recommended_method=METHOD, n_assays=r.n_assays, mean_spearman=r.mean_spearman,
                        mean_spearman_ci=fmt(r.mean_spearman, r.ci_lo, r.ci_hi), gain_over_VenusREM=r.mean_spearman - r0.mean_spearman,
                        gain_ci=f"no CI in existing CSVs; closest: M1c - B0 {rb.diff_ci}, M1c - B2 {rb2.diff_ci}",
                        availability="", source=f"{c}; {c0}; {cb}; {cb2}",
                        note="gain = difference of the two copied means (same 215 assays); script 26 did not run k = 24"))
        out.append(dict(k=24, split="position-blocked", availability=NOBLK))
        continue
    r, c = row("results/diversity/sparse_stack.csv", k=k, subset="B2 (95 models)"); r0, c0 = row("results/diversity/sparse_stack.csv", k=k, subset="B0 (VenusREM)")
    lo, hi = [-float(x) for x in r0.minus_B2_ci.split("[")[1].rstrip("]").split(",")][::-1]
    note = ""
    if k == 16:
        r12, c12 = row("results/diversity/sparse_stack.csv", k=16, subset="m = 12")
        note = (f"EXPLORATORY: greedy sparse stacks scored above B2 at k = 16 (m = 12: {r12.mean_ci}, minus B2 {r12.minus_B2_ci}; {c12}); "
                "chosen on training folds but not a pre-registered recommendation")
    if k == 48:
        note = "G7 (script 25): the spectral prior M1c adds nothing over B2 (-0.0003 [-0.0006, -0.0001], results/fewshot/gate_g7.csv line 2)"
    out.append(dict(k=k, split="random", recommended_method=METHOD, n_assays=r.n_assays, mean_spearman=r.mean_spearman, mean_spearman_ci=r.mean_ci,
                    gain_over_VenusREM=-r0.minus_B2, gain_ci=fmt(-r0.minus_B2, lo, hi, "+"), availability="", source=f"{c}; {c0} (minus_B2, sign flipped)", note=note))
    if k == 48:
        rb, cb = row("results/diversity/blocked_splits.csv", split="blocked", method="B2"); rg, cg = row("results/diversity/blocked_splits.csv", split="blocked", method="B2 - B0")
        rm, cm = row("results/diversity/blocked_splits.csv", split="blocked", method="m5 - B0")
        out.append(dict(k=48, split="position-blocked", recommended_method=METHOD, n_assays=rb.n_assays, mean_spearman=rb.mean_spearman, mean_spearman_ci=rb.mean_ci,
                        gain_over_VenusREM=rg.mean_spearman, gain_ci=rg.mean_ci, availability="available only at k = 48", source=f"{cb}; {cg}",
                        note=f"G11 passed; about half of the random-split gain. Post hoc: the 5-model stack gives m5 - B0 {rm.mean_ci} ({cm})"))
    else:
        out.append(dict(k=k, split="position-blocked", availability=NOBLK))
cols = ["k", "split", "recommended_method", "n_assays", "mean_spearman", "mean_spearman_ci", "gain_over_VenusREM", "gain_ci", "availability", "source", "note"]
pd.DataFrame(out)[cols].to_csv(SUB / "decision_table.csv", index=False)
print(pd.DataFrame(out)[["k", "split", "mean_spearman_ci", "gain_ci", "availability"]].to_string(index=False))

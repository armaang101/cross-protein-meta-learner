"""Command line: python -m imlo_stack --scores SCORES.csv --labels LABELS.csv --out PREDICTIONS.csv

SCORES.csv: one row per variant of ONE assay, an id column (default `mutant`) and one numeric column per zero-shot model.
            A ProteinGym assay CSV works as is: `mutated_sequence`, `DMS_score` and `DMS_score_bin` are ignored.
LABELS.csv: the k measured variants, with the same id column and a value column (default `DMS_score`).
Output:     id, prediction (order only), rank (1 = best), labeled; the fitted weights are printed.
"""
import argparse
import sys

import pandas as pd

from .stack import DEFAULT_LAMBDA, fit_predict


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m imlo_stack", description="Few-shot ridge stacker (script 25 B2) for one assay.")
    p.add_argument("--scores", required=True, help="CSV of per-variant zero-shot scores")
    p.add_argument("--labels", required=True, help="CSV of the k labeled variants")
    p.add_argument("--out", required=True, help="output CSV of predictions")
    p.add_argument("--id-col", default="mutant", help="variant id column in both CSVs (default: mutant)")
    p.add_argument("--label-col", default="DMS_score", help="measured value column in LABELS (default: DMS_score)")
    p.add_argument("--lam", type=float, default=DEFAULT_LAMBDA, help="ridge penalty (default: 100)")
    p.add_argument("--models", nargs="+", default=None, help="model columns to use (default: all numeric non-label columns)")
    a = p.parse_args(argv)
    scores = pd.read_csv(a.scores, float_precision="round_trip").set_index(a.id_col)
    lab = pd.read_csv(a.labels, float_precision="round_trip").set_index(a.id_col)[a.label_col]
    pred, w = fit_predict(scores, lab, lam=a.lam, models=a.models)
    pred.rename_axis(a.id_col).to_csv(a.out)
    print(f"{len(pred)} variants scored from {len(lab)} labels and {len(w)} models -> {a.out}")
    print(w.sort_values(key=abs, ascending=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

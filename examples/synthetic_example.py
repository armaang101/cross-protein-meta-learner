"""Tiny synthetic example: runs anywhere, no ProteinGym data needed.

    python examples/synthetic_example.py          (from the submission folder)

Builds one fake assay (400 variants, 5 "models" that each see the true fitness through different noise), labels 32
variants, fits the stacker and compares its held-out Spearman with each single model. Also writes
examples/synthetic_scores.csv and examples/synthetic_labels.csv, so the command-line entry point can be tried:

    python -m imlo_stack --scores examples/synthetic_scores.csv --labels examples/synthetic_labels.csv --out examples/synthetic_predictions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # make imlo_stack importable without installation
from imlo_stack import fit_predict, heldout_spearman, spearman  # noqa: E402


def make_assay(n=400, k=32, seed=0):
    rng = np.random.default_rng(seed)
    fitness = rng.normal(size=n)
    shared = rng.normal(size=n)                       # an error all models share
    noise_sd = [0.6, 0.9, 1.2, 1.5, 2.0]
    scores = pd.DataFrame({f"model_{j + 1}": fitness + 0.3 * shared + rng.normal(scale=s, size=n) for j, s in enumerate(noise_sd)},
                          index=pd.Index([f"V{i:04d}" for i in range(n)], name="mutant"))
    scores["DMS_score"] = fitness
    labeled = rng.choice(n, k, replace=False)
    labels = scores["DMS_score"].iloc[labeled]
    return scores, labels


if __name__ == "__main__":
    scores, labels = make_assay()
    scores.to_csv(HERE / "synthetic_scores.csv")
    labels.to_frame().to_csv(HERE / "synthetic_labels.csv")
    pred, w = fit_predict(scores, labels)             # DMS_score is ignored as a feature
    truth = scores["DMS_score"]
    held = ~pred["labeled"]
    print(f"variants {len(pred)}, labeled {int(pred['labeled'].sum())}, held out {int(held.sum())}")
    for m in [c for c in scores.columns if c != "DMS_score"]:
        print(f"  single {m}: held-out Spearman {spearman(scores.loc[held, m], truth[held]):.3f}")
    print(f"  stacker (lambda = 100): held-out Spearman {heldout_spearman(pred, truth):.3f}")
    print("weights:\n" + w.round(4).to_string())
    print("top 5 predicted variants:\n" + pred.sort_values("rank").head().to_string())

"""Few-shot ridge stacker over zero-shot variant-effect scores (the "B2" method of scripts/25_fewshot_stack.py).

For ONE assay:
  1. z-score every model's scores across all variants of the assay (population standard deviation);
  2. map the k measured labels to Blom normal scores, Phi^-1((rank - 0.375) / (k + 0.25)), with average ranks for ties;
  3. centre features and targets on the labeled set and fit ridge in dual form (k x k kernel), lambda = 100 by default;
  4. score every variant as Z @ w. As in script 25 there is no intercept: only the ORDER of the predictions is meaningful.

This reproduces script 25's B2 per draw (see tests/test_stack.py). Higher prediction = higher predicted DMS score
(ProteinGym orientation: higher DMS_score = fitter).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

DEFAULT_LAMBDA = 100.0
# columns of a ProteinGym assay CSV that are not model scores
NON_MODEL_COLUMNS = ("mutant", "mutated_sequence", "DMS_score", "DMS_score_bin", "DMS_bin_score")


def zscore(X):
    """Per-column z-score with the population standard deviation (script 13 `zscore`). Constant columns are an error."""
    X = np.asarray(X, dtype=float)
    sd = X.std(0)
    if (sd == 0).any():
        raise ValueError("constant model column(s): a z-score is undefined")
    return (X - X.mean(0)) / sd


def blom(v):
    """Blom normal scores of v (script 25 `blom`)."""
    r = rankdata(v)
    return norm.ppf((r - 0.375) / (len(v) + 0.25))


def dual_ridge(Fs, t, lam=DEFAULT_LAMBDA):
    """Centred ridge in dual form (script 25 `dual_ridge`, one lambda). Fs: k x p labeled features, t: k targets. Returns w (p,)."""
    Fc = Fs - Fs.mean(0)
    tc = t - t.mean()
    e, U = np.linalg.eigh(Fc @ Fc.T)
    alpha = U @ ((U.T @ tc) / (e + lam))
    return Fc.T @ alpha


def spearman(a, b):
    """Spearman correlation with average ranks. A constant prediction scores 0 (script 25 deviation 1)."""
    a = np.asarray(a, dtype=float)
    if np.ptp(a) == 0:
        return 0.0
    ra = rankdata(a) - (len(a) + 1) / 2
    rb = rankdata(b) - (len(b) + 1) / 2
    return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def fit_predict(scores, labels, lam=DEFAULT_LAMBDA, models=None):
    """Fit the stacker on the labeled variants of one assay and score every variant.

    Parameters
    ----------
    scores : pandas.DataFrame
        One row per variant of the assay, indexed by a unique variant id (for example the `mutant` string).
        Model columns hold the zero-shot scores (higher = predicted fitter). Columns named in NON_MODEL_COLUMNS
        and non-numeric columns are ignored unless `models` is given. No missing values are allowed.
    labels : pandas.Series or dict
        Measured scores of the k labeled variants, keyed by variant id. Every id must be in `scores`. k >= 2.
    lam : float
        Ridge penalty (script 25's B2 used 100 at every k and fold).
    models : list of str, optional
        Model columns to use, in this order. Default: every numeric column not in NON_MODEL_COLUMNS.

    Returns
    -------
    predictions : pandas.DataFrame
        Indexed like `scores`, columns `prediction` (relative score; order only), `rank` (1 = highest prediction,
        ties share the minimum rank) and `labeled` (True for the k training variants).
    weights : pandas.Series
        Fitted weight per model, in z-score units.
    """
    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame indexed by variant id")
    if not scores.index.is_unique:
        raise ValueError("variant ids in scores must be unique")
    labels = pd.Series(labels, dtype=float)
    if not labels.index.is_unique:
        raise ValueError("labeled variant ids must be unique")
    missing = labels.index.difference(scores.index)
    if len(missing):
        raise ValueError(f"{len(missing)} labeled id(s) not in scores, e.g. {list(missing[:3])}")
    if len(labels) < 2:
        raise ValueError("need at least 2 labeled variants")
    if labels.isna().any():
        raise ValueError("labels contain missing values")
    if models is None:
        models = [c for c in scores.columns if c not in NON_MODEL_COLUMNS and pd.api.types.is_numeric_dtype(scores[c])]
    if not models:
        raise ValueError("no model columns found")
    X = scores[list(models)].to_numpy(float)
    if np.isnan(X).any():
        raise ValueError("model scores contain missing values")
    Z = zscore(X)
    pos = scores.index.get_indexer(labels.index)
    t = blom(labels.to_numpy(float))
    if np.ptp(t) == 0:
        warnings.warn("all labels are tied: the fitted weights are zero and the prediction carries no ranking information")
    w = dual_ridge(Z[pos], t, lam)
    pred = Z @ w
    labeled = np.zeros(len(scores), bool)
    labeled[pos] = True
    out = pd.DataFrame({"prediction": pred, "rank": rankdata(-pred, method="min").astype(int), "labeled": labeled}, index=scores.index)
    return out, pd.Series(w, index=list(models), name="weight")


def heldout_spearman(predictions, truth):
    """Spearman of `prediction` with `truth` over the variants that were NOT labeled (the held-out set)."""
    held = predictions.index[~predictions["labeled"].to_numpy()]
    return spearman(predictions.loc[held, "prediction"].to_numpy(), pd.Series(truth).loc[held].to_numpy(float))


def recommended_models():
    """EXPLORATORY. The greedy 5-model subset (k = 48) that the diversity run (scripts/26_diversity_subset.py) selected most
    often across its five test folds, read from the packaged copy of results/diversity/chosen_models.csv.

    Not a validated recommendation: gate G9 FAILED under random splits (the 5-model stack kept 68% of the 95-model gain,
    0.5951 vs 0.6237), and the observation that it matches the 95-model stack under position-blocked splits
    (0.5827 vs 0.5798) is post hoc. Returns the model names in greedy order; a warning is issued on every call.
    """
    warnings.warn("recommended_models() is EXPLORATORY: G9 failed under random splits; the blocked-split match is post hoc")
    d = pd.read_csv(Path(__file__).parent / "data" / "chosen_models.csv", float_precision="round_trip")
    d = d[(d.subset == "unrestricted") & (d.k == 48) & (d.step <= 5)].sort_values(["test_fold", "step"])
    paths = {f: tuple(g.model) for f, g in d.groupby("test_fold")}
    counts = pd.Series([frozenset(p) for p in paths.values()]).value_counts(sort=False)
    best = counts.idxmax()  # ties -> the set seen first (lowest fold)
    return list(next(p for p in paths.values() if frozenset(p) == best))

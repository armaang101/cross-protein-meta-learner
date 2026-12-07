"""Classify each mutated site as floppy (predicted disordered) or folded from the protein sequence, and attach that class
to the stacker's predictions.

EXPLORATORY ADD-ON. Using these classes as extra model inputs did NOT pass its bars (scripts 36 and 37), so they do not
change any prediction. They are a caution column: in the project's tests, rank accuracy was lower at floppy sites.

    python -m imlo_stack.regions --pred predictions.csv --sequence-file protein.txt --out predictions_regions.csv

Needs the optional package `metapredict` (pip install metapredict; on Windows it compiles and needs C++ build tools).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD = 0.5   # disorder score at or above this = floppy (fixed before any result: results/compbio/PREREG.md)
_MUT = re.compile(r"^([A-Z])(\d+)([A-Z*])$")
NOTE = "floppy site: ranking was less accurate here in project tests"


def disorder_profile(sequence):
    """Per-residue disorder score (0 to 1) from metapredict."""
    try:
        import metapredict
    except ImportError as err:
        raise ImportError("install the optional package first: pip install metapredict") from err
    return np.asarray(metapredict.predict_disorder(sequence), float)


def site_classes(mutants, sequence, profile=None, threshold=THRESHOLD):
    """Table indexed by mutant string ("A12G" or "A12G:L45P"): site_disorder (mean over mutated sites), region, caution.

    `profile` lets you supply per-residue disorder scores yourself; otherwise metapredict computes them.
    The wild-type letter of every mutation must match `sequence` (positions start at 1)."""
    sequence = sequence.strip().upper()
    profile = disorder_profile(sequence) if profile is None else np.asarray(profile, float)
    if len(profile) != len(sequence):
        raise ValueError("disorder profile and sequence have different lengths")
    mutants = list(mutants)
    score = np.empty(len(mutants))
    for k, mutant in enumerate(mutants):
        positions = []
        for part in str(mutant).split(":"):
            hit = _MUT.match(part)
            if not hit:
                raise ValueError(f"cannot read mutation {part!r}; expected something like A12G")
            wt, pos = hit.group(1), int(hit.group(2))
            if not 1 <= pos <= len(sequence) or sequence[pos - 1] != wt:
                raise ValueError(f"{part}: wild-type letter does not match the sequence at position {pos}")
            positions.append(pos - 1)
        score[k] = profile[positions].mean()
    floppy = score >= threshold
    return pd.DataFrame({"site_disorder": score, "region": np.where(floppy, "floppy", "folded"), "caution": np.where(floppy, NOTE, "")},
                        index=pd.Index(mutants, name="mutant"))


def annotate(predictions, sequence, profile=None):
    """`predictions` (indexed by mutant, as returned by fit_predict) plus the three region columns. Predictions are unchanged."""
    return predictions.join(site_classes(predictions.index, sequence, profile))


def main(argv=None):
    ap = argparse.ArgumentParser(description="add floppy/folded caution columns to a predictions CSV")
    ap.add_argument("--pred", required=True, help="CSV with a mutant column (first column)")
    ap.add_argument("--sequence-file", required=True, help="text or FASTA file holding the wild-type sequence")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    lines = [ln.strip() for ln in Path(args.sequence_file).read_text().splitlines() if ln.strip() and not ln.startswith(">")]
    pred = pd.read_csv(args.pred, index_col=0)
    out = annotate(pred, "".join(lines))
    out.to_csv(args.out, index_label=pred.index.name or "mutant")
    print(f"{len(out)} variants, {(out.region == 'floppy').sum()} at floppy sites -> {args.out}")


if __name__ == "__main__":
    main()

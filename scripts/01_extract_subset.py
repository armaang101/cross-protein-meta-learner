"""Task 2: inventory the reference file and extract an ESM-2 / ProGen2 subset of the
ProteinGym v1.3 zero-shot substitution scores.

Usage: python -I 01_extract_subset.py <proteingym_dir>
Writes:
  <dir>/data/esm2_progen2_scores_subset.csv.gz   (DMS_id, mutant, DMS_score, model columns)
  <dir>/results/reference_column_coverage.csv
  <dir>/results/score_columns_per_assay.csv
"""
import sys, zipfile, io, os
import pandas as pd

root = sys.argv[1]
ref = pd.read_csv(os.path.join(root, "raw", "DMS_substitutions.csv"))
os.makedirs(os.path.join(root, "data"), exist_ok=True)
os.makedirs(os.path.join(root, "results"), exist_ok=True)

ESM2 = ["ESM2_8M", "ESM2_35M", "ESM2_150M", "ESM2_650M", "ESM2_3B", "ESM2_15B"]
PG2 = ["Progen2_small", "Progen2_medium", "Progen2_base", "Progen2_large", "Progen2_xlarge"]
MODELS = ESM2 + PG2

# --- reference coverage
cols = ["MSA_Neff_L", "MSA_N_eff", "MSA_num_seqs", "MSA_Neff_L_category", "taxon",
        "source_organism", "seq_len", "MSA_len", "coarse_selection_type", "selection_type", "UniProt_ID"]
cov = pd.DataFrame({
    "column": cols,
    "present": [c in ref.columns for c in cols],
    "non_null": [int(ref[c].notna().sum()) if c in ref.columns else 0 for c in cols],
    "n_assays": len(ref),
    "n_unique": [int(ref[c].nunique()) if c in ref.columns else 0 for c in cols],
})
cov.to_csv(os.path.join(root, "results", "reference_column_coverage.csv"), index=False)
print(cov.to_string(index=False))
print("\ntaxon counts:\n", ref["taxon"].value_counts(dropna=False).to_string())
print("\nMSA_Neff_L_category counts:\n", ref["MSA_Neff_L_category"].value_counts(dropna=False).to_string())

# --- extract subset
zpath = os.path.join(root, "raw", "zero_shot_substitutions_scores.zip")
out_path = os.path.join(root, "data", "esm2_progen2_scores_subset.csv.gz")
per_assay = []
first = True
with zipfile.ZipFile(zpath) as z, open(out_path, "wb") as fh:
    import gzip
    gz = gzip.GzipFile(fileobj=fh, mode="wb", compresslevel=9)
    names = [n for n in z.namelist() if n.endswith(".csv")]
    for n in sorted(names):
        dms_id = os.path.basename(n)[:-4]
        with z.open(n) as f:
            header = f.readline().decode().strip().split(",")
        missing = [m for m in MODELS if m not in header]
        use = ["mutant", "DMS_score"] + [m for m in MODELS if m in header]
        with z.open(n) as f:
            df = pd.read_csv(f, usecols=use)
        df.insert(0, "DMS_id", dms_id)
        for m in MODELS:
            if m not in df.columns:
                df[m] = float("nan")
        df = df[["DMS_id", "mutant", "DMS_score"] + MODELS]
        rec = {"DMS_id": dms_id, "n_variants": len(df), "missing_columns": ";".join(missing)}
        for m in MODELS:
            rec["nonnull_" + m] = int(df[m].notna().sum())
        per_assay.append(rec)
        gz.write(df.to_csv(index=False, header=first, float_format="%.6g").encode())
        first = False
    gz.close()

pa = pd.DataFrame(per_assay)
pa.to_csv(os.path.join(root, "results", "score_columns_per_assay.csv"), index=False)
print("\nassay files in zip:", len(pa), " total variants:", pa.n_variants.sum())
print("assays with any missing model column:", (pa.missing_columns != "").sum())
for m in MODELS:
    full = (pa["nonnull_" + m] == pa.n_variants).sum()
    print(f"{m:16s} assays fully scored: {full}/{len(pa)}  total non-null: {pa['nonnull_'+m].sum()}")
print("ref ids not in zip:", sorted(set(ref.DMS_id) - set(pa.DMS_id)))
print("zip ids not in ref:", sorted(set(pa.DMS_id) - set(ref.DMS_id)))
print("subset size (bytes):", os.path.getsize(out_path))

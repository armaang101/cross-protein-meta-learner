"""Build armaan_goyal_imlo_code.zip from the submission folder (Python only, no data, no generated files).

    python tools/build_zip.py

Writes the ZIP next to this submission folder's contents (submission/armaan_goyal_imlo_code.zip), with every file under
a top-level folder `armaan_goyal_imlo_code/`. Excluded: caches, the ZIP itself, PACKAGING_REPORT.md and example outputs.
"""
import zipfile
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]
NAME = "armaan_goyal_imlo_code"
OUT = SUB / f"{NAME}.zip"
ALLOWED = {".py", ".md", ".txt", ".csv"}
SKIP_NAMES = {OUT.name, "PACKAGING_REPORT.md", "synthetic_predictions.csv"}

files = sorted(p for p in SUB.rglob("*") if p.is_file() and p.suffix in ALLOWED and p.name not in SKIP_NAMES
               and "__pycache__" not in p.parts and not any(part.startswith(".") for part in p.relative_to(SUB).parts))
with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in files:
        z.write(p, f"{NAME}/{p.relative_to(SUB).as_posix()}")
print(f"{OUT.name}: {len(files)} files, {OUT.stat().st_size:,} bytes")

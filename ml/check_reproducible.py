"""
Checks that the results can be reproduced 
ssave a copy of the current results, rebuild everything from scratch, then compare. 
Every table should come out identical.

    python ml/check_reproducible.py save  results_copy     (1. keep a copy of the current results)
    python run_pipeline.py                                 (2. rebuild everything)
    python export_handoff.py
    python ml/run_ml.py
    python ml/check_reproducible.py compare results_copy   (3. compare)

It compares every .parquet file in handoff/ and outputs/ml/: same rows, same columns, same values. 
Decimal numbers count as the same if they differ by less than 1e-9 (rounding).
It also checks that every chart in outputs/figures/ is byte-for-byte the same picture.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_PATH = Path(__file__).parent.parent
FOLDERS = {"handoff": REPO_PATH / "handoff", "ml": REPO_PATH / "outputs" / "ml"}
FIGURES = REPO_PATH / "outputs" / "figures"
TOLERANCE = 1e-9

if len(sys.argv) != 3 or sys.argv[1] not in ("save", "compare"):
    raise SystemExit(__doc__)
action, copy_path = sys.argv[1], Path(sys.argv[2])

if action == "save":
    for name, folder in FOLDERS.items():
        (copy_path / name).mkdir(parents=True, exist_ok=True)
        for f in folder.glob("*.parquet"):
            shutil.copy2(f, copy_path / name / f.name)
    (copy_path / "figures").mkdir(parents=True, exist_ok=True)
    for f in FIGURES.glob("*.png"):
        shutil.copy2(f, copy_path / "figures" / f.name)
    print(f"Saved a copy of the results to {copy_path}")
    sys.exit()

all_same = True
for name, folder in FOLDERS.items():
    for old_path in sorted((copy_path / name).glob("*.parquet")):
        new_path = folder / old_path.name
        if not new_path.exists():
            print(f"MISSING    {name}/{old_path.name}")
            all_same = False
            continue
        a, b = pd.read_parquet(old_path), pd.read_parquet(new_path)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            print(f"DIFFERENT  {name}/{old_path.name}: shape {a.shape} vs {b.shape}")
            all_same = False
            continue
        # Row order doesn't matter (the database may return rows in a different order each
        # time), so sort both tables by their text and whole-number columns first.
        keys = [c for c in a.columns if not pd.api.types.is_float_dtype(a[c])]
        if keys:
            a = a.sort_values(keys, kind="stable").reset_index(drop=True)
            b = b.sort_values(keys, kind="stable").reset_index(drop=True)
        problems, worst = [], 0.0
        for col in a.columns:
            if pd.api.types.is_float_dtype(a[col]):
                x, y = a[col].to_numpy(float), b[col].to_numpy(float)
                diff = np.abs(x - y)
                d = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
                worst = max(worst, d)
                if (np.isnan(x) != np.isnan(y)).any() or d > TOLERANCE:
                    problems.append(f"{col} (biggest difference {d:.2e})")
            elif not a[col].astype(str).equals(b[col].astype(str)):
                problems.append(f"{col} ({int((a[col].astype(str) != b[col].astype(str)).sum())} rows differ)")
        status = "SAME" if not problems else "DIFFERENT"
        all_same &= not problems
        print(f"{status:10} {name}/{old_path.name:42} {len(a):>10,} rows   biggest decimal difference {worst:.1e}"
              + ("" if not problems else "\n           -> " + "; ".join(problems[:5])))

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for old_path in sorted((copy_path / "figures").glob("*.png")):
    new_path = FIGURES / old_path.name
    if not new_path.exists():
        print(f"MISSING    figures/{old_path.name}")
        all_same = False
    elif fingerprint(old_path) != fingerprint(new_path):
        print(f"DIFFERENT  figures/{old_path.name} (the picture changed)")
        all_same = False
    else:
        print(f"SAME       figures/{old_path.name}")

print("\nALL RESULTS IDENTICAL" if all_same else "\nSOME RESULTS DIFFER (see above)")

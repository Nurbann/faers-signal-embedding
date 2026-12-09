"""
Step 1 of ML. Health check of the 8-number table, before any ML.

Questions it answers:
1. How many pairs do we have, and how many were left out for missing a dimension?
2. Are any of the 8 numbers so alike that they say the same thing twice? (correlations;
   the PDF notes S and U both use the standard error)
3. Are there extreme values that could swamp the ML?
4. Do famous, well-known side effects show up strongly? If not, suspect a bug.

Run:  python ml/step1_health_check.py
Saves outputs/ml/health_*.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import FEATURES, SHORT, HANDOFF_PATH, load_signals, matrix, save

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

df = load_signals()
audit = pd.read_parquet(HANDOFF_PATH / "embedding_audit.parquet")

# 1. Size and missing dimensions
print("\n1. SIZE")
print(f"  All pairs (3+ reports): {len(audit):,}")
print(f"  Pairs with all 8 dimensions (used by the ML): {len(df):,} "
      f"({100 * len(df) / len(audit):.1f}%), {df.canonical_drug.nunique()} drugs, "
      f"{df.drug_class.nunique()} classes, {df.pt.nunique():,} side effects")

missing = pd.DataFrame({
    "dimension": FEATURES,
    "pct_pairs_missing_it": [100 * audit[c].isna().mean() for c in FEATURES],
})
print("\n  Share of all pairs missing each dimension:")
print(missing.round(1).to_string(index=False))

# Who gets left out: the complete pairs are the well-reported ones.
audit["in_ml"] = audit["is_complete"]
size = audit.groupby("in_ml")["n_reports"].median()
print(f"\n  Median reports per pair: in the ML {size.get(True, np.nan):.0f}, "
      f"left out {size.get(False, np.nan):.0f}")
drugs_out = sorted(set(audit.canonical_drug) - set(df.canonical_drug))
print(f"  Drugs with no pairs in the ML ({len(drugs_out)}): {', '.join(drugs_out)}")
save(missing, "health_missing_dimensions")

# 2. Correlations
# Spearman = based on ranks, so a few extreme values can't fake a strong correlation.
print("\n2. CORRELATIONS (Spearman, between the 8 raw dimensions)")
corr = df[FEATURES].corr(method="spearman")
corr.index = corr.columns = [SHORT[c] for c in FEATURES]
print(corr.round(2).to_string())
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.index[i + 1:]]
strong = [p for p in pairs if abs(p[2]) >= 0.5]
print("  Strongly related (|r| >= 0.5):", ", ".join(f"{a}-{b} {r:+.2f}" for a, b, r in strong) or "none")
print(f"  S vs U (both use the standard error): {corr.loc['S', 'U']:+.2f}")
save(corr.reset_index().rename(columns={"index": "dimension"}), "health_correlations")

# 3. Extreme values and how many different values each dimension takes
print("\n3. EXTREME VALUES (after scaling; a typical value is between -1 and 1)")
X = matrix(df)
extreme = pd.DataFrame({
    "dimension": FEATURES,
    "distinct_values": [df[c].nunique() for c in FEATURES],
    "min_scaled": X.min(axis=0),
    "max_scaled": X.max(axis=0),
    "pct_beyond_plus_minus_5": 100 * (np.abs(X) > 5).mean(axis=0),
})
print(extreme.round(2).to_string(index=False))
save(extreme, "health_extremes")

# 4. Known side effects (sanity check)
# Well-established reactions. All should be disproportionately reported (ROR above 1,
# lower CI above 1) against the curated universe. Source: product labels / textbooks.
KNOWN = [
    ("lisinopril", "ANGIOEDEMA"), ("ramipril", "ANGIOEDEMA"), ("enalapril", "ANGIOEDEMA"),
    ("lisinopril", "COUGH"), ("ramipril", "COUGH"),
    ("atorvastatin", "MYALGIA"), ("simvastatin", "RHABDOMYOLYSIS"), ("rosuvastatin", "MYALGIA"),
    ("levofloxacin", "TENDON RUPTURE"), ("ciprofloxacin", "TENDONITIS"),
    ("clavulanate / amoxicillin", "HEPATITIS CHOLESTATIC"),
    ("omeprazole", "HYPOMAGNESAEMIA"), ("pantoprazole", "HYPOMAGNESAEMIA"),
    # outside the 5 classes in the ML (should be in audit, not in the ML table)
    ("canagliflozin", "TOE AMPUTATION"), ("metformin", "LACTIC ACIDOSIS"),
    ("rivaroxaban", "GASTROINTESTINAL HAEMORRHAGE"),
]
known = pd.DataFrame(KNOWN, columns=["canonical_drug", "pt"])
known = known.merge(audit[["canonical_drug", "pt", "n_reports", "ror_global", "ror_global_low",
                           "comparator_robustness", "dimensions_available"]],
                    on=["canonical_drug", "pt"], how="left")
known["in_ml"] = known.set_index(["canonical_drug", "pt"]).index.isin(
    df.set_index(["canonical_drug", "pt"]).index)
known["signal"] = known["ror_global_low"] > 1
print("\n4. KNOWN SIDE EFFECTS (should all be signal = True)")
print(known.round(2).to_string(index=False))
found = known.dropna(subset=["ror_global"])
print(f"  {int(found.signal.sum())} of {len(found)} found pairs are signals; "
      f"{known.ror_global.isna().sum()} not found at all (fewer than 3 reports or different PT name).")
save(known, "health_known_side_effects")

"""
PDF Section 9 - Temporal Signal Construction (check)

Calculates persistence, trend, volatility and recent acceleration in SQL, 
because running the PDF's Python function 345,000 times would be slow. 
This script checks that gives the same answers: it runs the PDF's own
temporal_features() code, copied exactly from PDF section 9.1 on a random sample of
pair x comparator combinations and compares the results with the temporal_features table.
It only prints results, it doesn't change anything.

Needs pandas and scikit-learn (pip install pandas scikit-learn), and
pipeline/section9_temporal.py to have been run first.
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

DATABASE_PATH = Path(__file__).parent.parent / "data" / "faers.duckdb"
SAMPLE_SIZE = 2000
TOLERANCE = 1e-9                                                            # differences smaller than this are just rounding


# Function from PDF 9.1 copied exactly, 
# with a few minor changes to make it work with our dataframes instead of the PDF's R dataframes.
def temporal_features(year_df, signal_threshold=1.0, min_count=3):
    x = year_df.loc[year_df["n_reports"] >= min_count].copy()
    x = x.replace([np.inf, -np.inf], np.nan).dropna(subset=["ror"])

    if len(x) < 3:
        return {
            "persistence": np.nan,
            "trend": np.nan,
            "volatility": np.nan,
            "recent_acceleration": np.nan
        }

    x["log_ror"] = np.log(x["ror"])
    persistence = (x["ror_low"] > signal_threshold).mean()

    model = LinearRegression().fit(x[["year"]], x["log_ror"])
    trend = float(model.coef_[0])
    volatility = float(x["log_ror"].std(ddof=1))

    split = max(2, len(x)//2)
    early = x.iloc[:-split] if len(x) > split else x.iloc[:0]
    recent = x.iloc[-split:]

    def slope(z):
        if len(z) < 2:
            return np.nan
        m = LinearRegression().fit(z[["year"]], z["log_ror"])
        return float(m.coef_[0])

    acceleration = slope(recent) - slope(early) if len(early) >= 2 else np.nan

    return {
        "persistence": persistence,
        "trend": trend,
        "volatility": volatility,
        "recent_acceleration": acceleration
    }


# A random sample of our results, and their yearly rows
con = duckdb.connect(str(DATABASE_PATH), read_only=True)

# REPEATABLE (42) = the same "random" sample every time the script runs.
ours = con.sql(f"""
    SELECT * FROM temporal_features USING SAMPLE reservoir({SAMPLE_SIZE} ROWS) REPEATABLE (42)
""").df()
con.register("sample_keys", ours[["canonical_drug", "pt", "comparator"]])

# The PDF's function expects columns n_reports, ror, ror_low, year, sorted by year.
yearly = con.sql("""
    SELECT a.canonical_drug, a.pt, a.comparator, a.year, a.a AS n_reports, a.ror, a.ror_low
    FROM signal_features_annual a
    JOIN sample_keys k USING (canonical_drug, pt, comparator)
    ORDER BY a.canonical_drug, a.pt, a.comparator, a.year
""").df()
con.close()


# Run the PDF's function on each sampled pair and compare
features = ["persistence", "trend", "volatility", "recent_acceleration"]
groups = dict(list(yearly.groupby(["canonical_drug", "pt", "comparator"])))
empty_years = yearly.iloc[:0]           # pairs with no eligible years at all

results = []
for row in ours.itertuples(index=False):
    year_df = groups.get((row.canonical_drug, row.pt, row.comparator), empty_years)
    pdf = temporal_features(year_df.reset_index(drop=True))
    for feature in features:
        ours_value = getattr(row, feature)
        ours_value = np.nan if ours_value is None or pd.isna(ours_value) else float(ours_value)
        pdf_value = pdf[feature]
        both_empty = np.isnan(ours_value) and np.isnan(pdf_value)
        difference = 0.0 if both_empty else abs(ours_value - pdf_value)
        results.append((feature, both_empty, difference))

check = pd.DataFrame(results, columns=["feature", "both_empty", "difference"])
check["match"] = check["both_empty"] | (check["difference"] < TOLERANCE)

print(f"Compared {len(ours):,} random pair x comparator rows with the PDF's temporal_features():\n")
summary = check.groupby("feature").agg(
    rows=("match", "size"),
    matching=("match", "sum"),
    both_empty=("both_empty", "sum"),
    biggest_difference=("difference", lambda d: d[np.isfinite(d)].max()),
)
print(summary.to_string())
print("\nAll match." if check["match"].all() else "\nSOME DON'T MATCH - check the rows above.")

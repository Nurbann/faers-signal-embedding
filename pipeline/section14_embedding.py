"""
PDF Section 14 - The Eight-Dimensional Interpretable Signal Embedding

Builds three tables and saves them in data/faers.duckdb:
    embedding_audit:    every Drug x Outcome pair (121,439) with its 8 dimensions and the inputs
                        each one was calculated from, plus is_complete (all 8 present). This is
                        the PDF's `embedding` table before incomplete rows are dropped.
    signal_embeddings:  the embedding itself, only pairs with all 8 dimensions (the PDF's
                        model_data), with the raw values, the robust-scaled values (for the
                        machine learning in section 15 onwards) and 0-100 display scores
    embedding_scaling:  the median and IQR used to scale each dimension, so anyone can
                        reproduce or undo the scaling

PDF section 14 specifies:   Z_AO = [S, R, P, T, V, H, C, U]
    S  signal_strength            = log(ROR_global) / (1 + SE_logROR)
    R  comparator_robustness      section 11
    P  persistence                section 9  (curated_universe)
    T  trend                      section 9  (curated_universe)
    V  volatility                 section 9  (curated_universe)
    H  demographic_heterogeneity  section 10 (curated_universe)
    C  class_anomaly              section 12
    U  uncertainty                section 13

Following the PDF's code from section 24 steps 10-11:
- model_data = embedding.dropna(subset=feature_cols): only pairs with all 8 dimensions are
  kept for the embedding.
- RobustScaler: x_scaled = (x - median) / IQR, fitted on model_data (section 14.2).
- Display scores: percentile_score(s) = s.rank(pct=True) * 100 (section 19).

Requires sections 8 to 13 to have been run first. Needs pandas and scikit-learn.
"""

from pathlib import Path
import duckdb
from sklearn.preprocessing import RobustScaler

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

# The PDF's names for the 8 dimensions, in the PDF's order.
feature_cols = [
    "signal_strength",
    "comparator_robustness",
    "persistence",
    "trend",
    "volatility",
    "demographic_heterogeneity",
    "class_anomaly",
    "uncertainty",
]


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
for needed, script in [("signal_features", "section8_signals.py"),
                       ("temporal_features", "section9_temporal.py"),
                       ("demographic_features", "section10_demographics.py"),
                       ("robustness_features", "section11_robustness.py"),
                       ("class_anomaly_features", "section12_class_anomaly.py"),
                       ("uncertainty_features", "section13_uncertainty.py")]:
    if needed not in tables:
        raise SystemExit(f"{needed} not found - run pipeline/{script} first.")


# All 8 dimensions for every pair, with their inputs for table embedding_audit
# One row per pair, starting from its curated_universe result in section 8 (ROR_global) and
# joining on each feature table. P / T / V / H use the curated_universe comparator.
# The inputs (e.g. eligible_years, n_peers) are kept so every number can be checked.
con.execute("""
    CREATE OR REPLACE TABLE embedding_audit AS
    SELECT s.canonical_drug, s.drug_class, s.pt, s.soc,

           -- S: signal strength (PDF 14.1)
           s.a                                         AS n_reports,
           s.ror                                       AS ror_global,
           s.ror_low                                   AS ror_global_low,
           s.ror_high                                  AS ror_global_high,
           s.se_log_ror,
           ln(s.ror) / (1 + s.se_log_ror)              AS signal_strength,

           -- R: comparator robustness (section 11)
           r.valid_comparators, r.signal_comparators,
           r.signal_curated_universe, r.signal_same_class, r.signal_pairwise,
           r.robustness                                AS comparator_robustness,

           -- P, T, V: temporal features (section 9)
           t.eligible_years,
           t.persistence, t.trend, t.volatility, t.recent_acceleration,

           -- H: demographic heterogeneity (section 10)
           d.ror_male, d.ror_female, d.ror_under_65, d.ror_65_plus, d.usable_strata,
           d.heterogeneity                             AS demographic_heterogeneity,

           -- C: class anomaly (section 12)
           c.n_peers, c.peer_mean_log_ror, c.peer_sd_log_ror,
           c.class_anomaly,

           -- U: uncertainty (section 13)
           u.uncertainty, u.ci_width_log

    FROM signal_features s
    JOIN robustness_features r    ON r.canonical_drug = s.canonical_drug AND r.pt = s.pt
    JOIN temporal_features t      ON t.canonical_drug = s.canonical_drug AND t.pt = s.pt
                                 AND t.comparator = 'curated_universe'
    JOIN demographic_features d   ON d.canonical_drug = s.canonical_drug AND d.pt = s.pt
                                 AND d.comparator = 'curated_universe'
    JOIN class_anomaly_features c ON c.canonical_drug = s.canonical_drug AND c.pt = s.pt
    JOIN uncertainty_features u   ON u.canonical_drug = s.canonical_drug AND u.pt = s.pt
    WHERE s.comparator = 'curated_universe'
""")

# How many of the 8 dimensions each pair has, and whether it has all of them.
present = " + ".join(f"({col} IS NOT NULL)::INTEGER" for col in feature_cols)
con.execute(f"ALTER TABLE embedding_audit ADD COLUMN dimensions_available INTEGER")
con.execute(f"ALTER TABLE embedding_audit ADD COLUMN is_complete BOOLEAN")
con.execute(f"UPDATE embedding_audit SET dimensions_available = {present}")
con.execute("UPDATE embedding_audit SET is_complete = dimensions_available = 8")


# Keep only complete pairs (the PDF's dropna)
# .df() turns the DuckDB result into a pandas table, which is what the PDF's code uses.
embedding = con.sql(f"""
    SELECT canonical_drug, drug_class, pt, soc, n_reports, {', '.join(feature_cols)}
    FROM embedding_audit
    ORDER BY canonical_drug, pt
""").df()


# PDF section 24 step 11
model_data = embedding.dropna(subset=feature_cols).copy()


# Robust scaling
# RobustScaler subtracts each dimension's median and divides by its IQR (the range of the
# middle 50%), so every dimension ends up on a comparable scale and extreme values don't
# dominate. Fitted on model_data, as in the PDF's code.
scaler = RobustScaler()
X = scaler.fit_transform(model_data[feature_cols])
for i, col in enumerate(feature_cols):
    model_data[col + "_scaled"] = X[:, i]


# Chunk 5: Display scores from PDF section 19
# 0-100 percentile of each raw dimension, for people to read (e.g. persistence_score 85 =
# higher persistence than 85% of pairs). Only for display; the scaled values are the
# scientific variables.
def percentile_score(s):
    return s.rank(pct=True) * 100

for col in feature_cols:
    model_data[col + "_score"] = percentile_score(model_data[col])


# Save signal_embeddings and embedding_scaling
# register() lets DuckDB read the pandas table, so it can be saved like any other table.
con.register("model_data_df", model_data)
con.execute("CREATE OR REPLACE TABLE signal_embeddings AS SELECT * FROM model_data_df")

# center_ = the median, scale_ = the IQR that RobustScaler used for each dimension.
scaling_rows = [
    (col, float(scaler.center_[i]), float(scaler.scale_[i]),
     int(model_data[col].count()), float(model_data[col].min()), float(model_data[col].max()))
    for i, col in enumerate(feature_cols)
]
con.execute("""
    CREATE OR REPLACE TABLE embedding_scaling (
        dimension VARCHAR, median DOUBLE, iqr DOUBLE, pairs INTEGER, raw_min DOUBLE, raw_max DOUBLE)
""")
con.executemany("INSERT INTO embedding_scaling VALUES (?, ?, ?, ?, ?, ?)", scaling_rows)


# Print a summary so we can check the results
print("embedding_audit: pairs by number of dimensions available")
con.sql("""
    SELECT dimensions_available, count(*) AS pairs,
           round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
    FROM embedding_audit GROUP BY 1 ORDER BY 1
""").show()

print("signal_embeddings (complete pairs only):")
con.sql("""
    SELECT count(*) AS pairs, count(DISTINCT canonical_drug) AS drugs,
           count(DISTINCT drug_class) AS classes, count(DISTINCT pt) AS outcomes
    FROM signal_embeddings
""").show()
con.sql("""
    SELECT drug_class, count(DISTINCT canonical_drug) AS drugs, count(*) AS pairs
    FROM signal_embeddings GROUP BY 1 ORDER BY pairs DESC
""").show()

print("embedding_scaling (median and IQR used for each dimension):")
con.sql("SELECT dimension, round(median, 3) AS median, round(iqr, 3) AS iqr, pairs, "
        "round(raw_min, 3) AS raw_min, round(raw_max, 3) AS raw_max FROM embedding_scaling").show()

# After scaling, every dimension's median should be 0 (and its IQR 1).
print("Check: median of each scaled dimension (should all be 0):")
con.sql("SELECT " + ", ".join(f"round(median({c}_scaled), 6) AS {c}" for c in feature_cols)
        + " FROM signal_embeddings").show(max_width=250)

print("Example: statins x MYALGIA")
con.sql("SELECT canonical_drug, " + ", ".join(f"round({c}, 2) AS {c}" for c in feature_cols)
        + " FROM signal_embeddings WHERE drug_class = 'Statin' AND pt = 'MYALGIA' ORDER BY canonical_drug"
        ).show(max_width=250)

con.close()
print(f"Saved embedding_audit, signal_embeddings and embedding_scaling to {DATABASE_PATH}")

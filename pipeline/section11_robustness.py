"""
PDF Section 11 - Comparator Robustness

Builds one table and saves it in data/faers.duckdb:
    robustness_features:  one row per Drug x Outcome pair with the comparator robustness
                          feature R and which comparators showed a signal

PDF section 11 Specifies:
    R = (# valid comparators with positive lower confidence bound) / (# valid comparators)

"Positive lower confidence bound" means the lower end of the 95% CI of log(ROR) is above 0,
which is the same as ror_low > 1, the is_signal column from section 8 (all years together).

A valid comparator is one with a result in signal_features. The 6 drugs alone in their class
have no same_class comparator, so their R is out of 2 instead of 3.

Requires pipeline/section8_signals.py to have been run first.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
if "signal_features" not in tables:
    raise SystemExit("signal_features not found - run pipeline/section8_signals.py first.")


# R for every pair
# count(*) = valid comparators (rows the pair has in signal_features).
# The three signal_ columns show which comparators had a signal (NULL = no such comparator),
# so it's easy to see where R came from.
con.execute("""
    CREATE OR REPLACE TABLE robustness_features AS
    SELECT canonical_drug, drug_class, pt, soc,
           count(*)                                          AS valid_comparators,
           count(*) FILTER (WHERE is_signal)                 AS signal_comparators,
           count(*) FILTER (WHERE is_signal) / count(*)      AS robustness,
           any_value(is_signal) FILTER (WHERE comparator = 'curated_universe') AS signal_curated_universe,
           any_value(is_signal) FILTER (WHERE comparator = 'same_class')       AS signal_same_class,
           any_value(is_signal) FILTER (WHERE comparator = 'pairwise')         AS signal_pairwise
    FROM signal_features
    GROUP BY canonical_drug, drug_class, pt, soc
    ORDER BY canonical_drug, pt
""")


# Print a summary so we can check the results
print("robustness_features: pairs by R")
con.sql("""
    SELECT valid_comparators, signal_comparators, round(robustness, 2) AS robustness,
           count(*) AS pairs, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
    FROM robustness_features
    GROUP BY ALL ORDER BY valid_comparators, signal_comparators
""").show()

print("Which comparators signal together (pairs with 3 comparators):")
con.sql("""
    SELECT signal_curated_universe AS c1, signal_same_class AS c2, signal_pairwise AS c3,
           count(*) AS pairs
    FROM robustness_features WHERE valid_comparators = 3
    GROUP BY ALL ORDER BY pairs DESC
""").show()

print("Examples:")
con.sql("""
    SELECT canonical_drug, pt, signal_curated_universe AS c1, signal_same_class AS c2,
           signal_pairwise AS c3, round(robustness, 2) AS robustness
    FROM robustness_features
    WHERE (canonical_drug, pt) IN (('rivaroxaban', 'GASTROINTESTINAL HAEMORRHAGE'),
                                   ('atorvastatin', 'MYALGIA'),
                                   ('lisinopril', 'ANGIOEDEMA'),
                                   ('metformin', 'LACTIC ACIDOSIS'))
""").show(max_width=200)

con.close()
print(f"Saved robustness_features to {DATABASE_PATH}")

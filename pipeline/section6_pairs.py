"""
PDF Section 6 - Unit of Analysis: Drug x Outcome

Builds one table and saves it in data/faers.duckdb:
    eligible_pairs:   every Drug x Outcome (MedDRA PT) pair with at least MIN_REPORTS
                      reports, and how many reports it has

PDF section 6:
- "Every sufficiently supported Drug x Outcome pair becomes one analytical object."
- "Multiple events reported in one case generate multiple Drug x Outcome links, but the
  same report should not contribute more than once to the same pair."
- "N(A,O) >= 3 for exploratory display; higher thresholds should be tested in
  sensitivity analyses."

Requires pipeline/section3_drugs.py and pipeline/section5_events.py to have been run
first (uses report_drugs and report_events).
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

# Pair needs at least this many reports to be analysed.
MIN_REPORTS = 3


# Open the database and check everything we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
for needed, script in [("report_drugs", "section3_drugs.py"), ("report_events", "section5_events.py")]:
    if needed not in tables:
        raise SystemExit(f"{needed} not found - run pipeline/{script} first.")


# Count reports for every Drug x Outcome pair
# Joining report_drugs and report_events on report_id gives every (report, drug, PT)
# A report with 2 suspect drugs and 3 reactions gives (2 x 3) = 6 links.
con.execute("""
    CREATE OR REPLACE TEMP TABLE all_pairs AS
    SELECT d.canonical_drug,
           d.drug_class,
           e.pt,
           any_value(e.soc)             AS soc,
           count(DISTINCT d.report_id)  AS n_reports
    FROM report_drugs d
    JOIN report_events e ON e.report_id = d.report_id
    GROUP BY d.canonical_drug, d.drug_class, e.pt
""")


# Keep only pairs with at least MIN_REPORTS reports
con.execute(f"""
    CREATE OR REPLACE TABLE eligible_pairs AS
    SELECT canonical_drug, drug_class, pt, soc, n_reports
    FROM all_pairs
    WHERE n_reports >= {MIN_REPORTS}
    ORDER BY canonical_drug, n_reports DESC
""")



# Print a summary so we can check the results

print("All Drug x Outcome pairs vs eligible pairs:")
con.sql(f"""
    SELECT (SELECT count(*) FROM all_pairs)                     AS all_pairs,
           count(*)                                             AS eligible_pairs,
           count(DISTINCT canonical_drug)                       AS drugs,
           count(DISTINCT pt)                                   AS pts,
           count(*) - count(DISTINCT (canonical_drug, pt))      AS duplicate_pairs
    FROM eligible_pairs
""").show()

# How many pairs survive stricter cutoffs.
print("Pairs remaining at different minimum report counts:")
con.sql("""
    SELECT count(*) FILTER (WHERE n_reports >= 3)   AS at_least_3,
           count(*) FILTER (WHERE n_reports >= 5)   AS at_least_5,
           count(*) FILTER (WHERE n_reports >= 10)  AS at_least_10,
           count(*) FILTER (WHERE n_reports >= 50)  AS at_least_50
    FROM all_pairs
""").show()

print("Eligible pairs per drug:")
con.sql("""
    SELECT canonical_drug, drug_class, count(*) AS eligible_pairs, sum(n_reports) AS total_links
    FROM eligible_pairs
    GROUP BY canonical_drug, drug_class
    ORDER BY eligible_pairs DESC
""").show(max_rows=60, max_width=200)

print("Biggest pairs:")
con.sql("""
    SELECT canonical_drug, pt, n_reports
    FROM eligible_pairs
    ORDER BY n_reports DESC
    LIMIT 10
""").show(max_width=200)

con.close()
print(f"Saved eligible_pairs to {DATABASE_PATH}")

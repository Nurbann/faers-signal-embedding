"""
PDF Section 13 - Statistical Uncertainty

Builds one table and saves it in data/faers.duckdb:
    uncertainty_features:  one row per Drug x Outcome pair with the uncertainty feature U

PDF section 13 Specifies:
- "The embedding should explicitly include uncertainty so that rare, highly unstable signals
  do not look equivalent to well-supported signals."
- U = width of the log-scale confidence interval, or the standard error of log(ROR).
- "For display, convert uncertainty to a stability score if preferred:
   Stability_display = 100 x [1 - percentile_rank(U)]"

We use the standard error of log(ROR) (se_log_ror from section 8, curated_universe, all years).
The CI width is just 2 x 1.96 x that, so both of the PDF's options rank pairs the same way;
the width is stored too.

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


# U for every pair for table uncertainty_features
# ci_width_log = log(ror_high) - log(ror_low) = 2 x 1.96 x se_log_ror.
# percent_rank() gives each pair's position from 0 (lowest U) to 1 (highest U), so
# stability_display is 100 for the most precise pair and 0 for the least precise.
con.execute("""
    CREATE OR REPLACE TABLE uncertainty_features AS
    SELECT canonical_drug, drug_class, pt, soc,
           a                                          AS n_reports,
           se_log_ror                                 AS uncertainty,
           ln(ror_high) - ln(ror_low)                 AS ci_width_log,
           100 * (1 - percent_rank() OVER (ORDER BY se_log_ror)) AS stability_display
    FROM signal_features
    WHERE comparator = 'curated_universe'
    ORDER BY canonical_drug, pt
""")


# Print a summary so we can check the results
print("uncertainty_features:")
con.sql("""
    SELECT count(*) AS pairs, count(uncertainty) AS with_u,
           round(min(uncertainty), 3) AS u_min, round(median(uncertainty), 3) AS u_median,
           round(max(uncertainty), 3) AS u_max
    FROM uncertainty_features
""").show()

# More reports = more precise, so U should fall as the number of reports grows.
print("Uncertainty by number of reports:")
con.sql("""
    SELECT CASE WHEN n_reports < 5 THEN '3-4' WHEN n_reports < 10 THEN '5-9'
                WHEN n_reports < 50 THEN '10-49' WHEN n_reports < 500 THEN '50-499'
                ELSE '500+' END AS reports,
           count(*) AS pairs, round(median(uncertainty), 3) AS median_u,
           round(median(stability_display), 1) AS median_stability
    FROM uncertainty_features
    GROUP BY 1 ORDER BY min(n_reports)
""").show()

print("Example: rivaroxaban x GASTROINTESTINAL HAEMORRHAGE vs a 3-report pair")
con.sql("""
    (SELECT canonical_drug, pt, n_reports, round(uncertainty, 4) AS uncertainty,
            round(ci_width_log, 3) AS ci_width_log, round(stability_display, 1) AS stability_display
     FROM uncertainty_features
     WHERE canonical_drug = 'rivaroxaban' AND pt = 'GASTROINTESTINAL HAEMORRHAGE')
    UNION ALL
    (SELECT canonical_drug, pt, n_reports, round(uncertainty, 4), round(ci_width_log, 3),
            round(stability_display, 1)
     FROM uncertainty_features
     WHERE canonical_drug = 'rivaroxaban' AND n_reports = 3
     ORDER BY pt LIMIT 1)
""").show(max_width=200)

con.close()
print(f"Saved uncertainty_features to {DATABASE_PATH}")

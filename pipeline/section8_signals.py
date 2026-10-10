"""
PDF Section 8 - Contingency Table and Disproportionality Statistics

Builds one table and saves it in data/faers.duckdb:
    signal_features:  for every eligible Drug x Outcome pair from section 6 and each of its
                      comparators from section 7, create a 2x2 tabble, explained below.

The 2x2 table, for target drug A, outcome O and comparison group D:
                          outcome O      other outcomes
    target drug A         a              b
    comparison group D    c              d

    Formulas from PDF:
    ROR    = (a/b) / (c/d) = ad / bc
    95% CI = exp( log(ROR) +/- 1.96 * sqrt(1/a + 1/b + 1/c + 1/d) )
    PRR    = [a/(a+b)] / [c/(c+d)]
    RF     = a / (a+b)
    If any of a, b, c, d is 0, 0.5 is added to all four before ROR / CI / PRR
    (the continuity correction in the PDF's ror_from_counts / prr_from_counts).

Counting rules:
- Every count is distinct reports.
- Reports that also have the target drug as a suspect are left out of the comparison
  group, so no report is on both sides (see pipeline/section7_comparators.py).

Not included yet: a shrinkage / Bayesian statistic (PDF 8.2). The PDF allows ROR + CI
first, with a validated shrinkage measure added before definitive conclusions.

Requires sections 3, 5, 6 and 7 to have been run first.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

# From the PDF's ror_from_counts / prr_from_counts.
CONTINUITY = 0.5        # added to every cell when any cell is 0
Z_95 = 1.96             # for the 95% confidence interval


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
for needed, script in [("report_drugs", "section3_drugs.py"), ("report_events", "section5_events.py"),
                       ("eligible_pairs", "section6_pairs.py"), ("comparator_sets", "section7_comparators.py")]:
    if needed not in tables:
        raise SystemExit(f"{needed} not found - run pipeline/{script} first.")


# Find totals we need for the counts
# all_reports    = every report in our data (reports with at least one of our drugs as suspect)
# drug_totals    = reports per drug             -> a + b
# outcome_totals = reports per outcome (PT)     -> used for C1's c
con.execute("""
    CREATE OR REPLACE TEMP TABLE drug_totals AS
    SELECT canonical_drug, count(DISTINCT report_id) AS n_drug
    FROM report_drugs GROUP BY canonical_drug
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE outcome_totals AS
    SELECT pt, count(DISTINCT report_id) AS n_outcome
    FROM report_events
    WHERE report_id IN (SELECT report_id FROM report_drugs)
    GROUP BY pt
""")
all_reports = con.sql("SELECT count(DISTINCT report_id) FROM report_drugs").fetchone()[0]


# Counts for C1, the curated universe
# The comparison group is every report WITHOUT the target drug, so:
#   a = reports with drug and outcome (n_reports from eligible_pairs)
#   b = drug's other reports                 = n_drug - a
#   c = outcome's reports without the drug   = n_outcome - a
#   d = rest of the comparison group         = (all_reports - n_drug) - c
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE counts_c1 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc,
           'curated_universe'                             AS comparator,
           p.n_reports                                    AS a,
           t.n_drug - p.n_reports                         AS b,
           o.n_outcome - p.n_reports                      AS c,
           ({all_reports} - t.n_drug) - (o.n_outcome - p.n_reports) AS d
    FROM eligible_pairs p
    JOIN drug_totals t    USING (canonical_drug)
    JOIN outcome_totals o USING (pt)
""")


# Counts for C2 (same class) and C3 (pairwise)
# Comparison group = reports of the drugs listed in comparator_sets, minus any report that
# also has the target drug (the ANTI JOIN keeps only rows with no match in target_reports).
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_reports AS
    SELECT DISTINCT cs.target_drug, cs.comparator, rd.report_id
    FROM comparator_sets cs
    JOIN report_drugs rd ON rd.canonical_drug = cs.reference_drug
    WHERE cs.comparator IN ('same_class', 'pairwise')
""")
con.execute("""
    DELETE FROM group_reports g
    USING report_drugs t
    WHERE t.canonical_drug = g.target_drug AND t.report_id = g.report_id
""")

# n_group = comparison group size (c + d); c = comparison group reports with the outcome.
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_sizes AS
    SELECT target_drug, comparator, count(*) AS n_group
    FROM group_reports GROUP BY target_drug, comparator
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_outcomes AS
    SELECT g.target_drug, g.comparator, e.pt, count(*) AS c
    FROM group_reports g
    JOIN report_events e ON e.report_id = g.report_id
    GROUP BY g.target_drug, g.comparator, e.pt
""")

# One row per eligible pair and comparator. If the outcome never appears in the
# comparison group there's no group_outcomes row, so coalesce(c, 0) makes c = 0.
con.execute("""
    CREATE OR REPLACE TEMP TABLE counts_c2_c3 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc,
           s.comparator,
           p.n_reports                              AS a,
           t.n_drug - p.n_reports                   AS b,
           coalesce(go.c, 0)                        AS c,
           s.n_group - coalesce(go.c, 0)            AS d
    FROM eligible_pairs p
    JOIN drug_totals t  USING (canonical_drug)
    JOIN group_sizes s  ON s.target_drug = p.canonical_drug
    LEFT JOIN group_outcomes go
           ON go.target_drug = p.canonical_drug AND go.comparator = s.comparator AND go.pt = p.pt
""")


# The statistics
# continuity_applied: True if any cell is 0. Then 0.5 is added to all four (a_, b_, c_, d_)
# before ROR / CI / PRR, otherwise the formulas would divide by zero.
# se_log_ror = standard error of log(ROR), kept because sections 13-14 use it (uncertainty U,
# signal strength S). RF uses the real counts. is_signal = lower CI bound above 1, the rule
# sections 9 and 11 use.
con.execute(f"""
    CREATE OR REPLACE TABLE signal_features AS
    WITH counts AS (
        SELECT * FROM counts_c1
        UNION ALL
        SELECT * FROM counts_c2_c3
    ),
    corrected AS (
        SELECT *,
               least(a, b, c, d) = 0 AS continuity_applied,
               a + CASE WHEN least(a, b, c, d) = 0 THEN {CONTINUITY} ELSE 0 END AS a_,
               b + CASE WHEN least(a, b, c, d) = 0 THEN {CONTINUITY} ELSE 0 END AS b_,
               c + CASE WHEN least(a, b, c, d) = 0 THEN {CONTINUITY} ELSE 0 END AS c_,
               d + CASE WHEN least(a, b, c, d) = 0 THEN {CONTINUITY} ELSE 0 END AS d_
        FROM counts
    ),
    stats AS (
        SELECT *,
               (a_ * d_) / (b_ * c_)                       AS ror,
               sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_)     AS se_log_ror,
               (a_ / (a_ + b_)) / (c_ / (c_ + d_))         AS prr,
               a / (a + b)                                 AS rf
        FROM corrected
    )
    SELECT canonical_drug, drug_class, pt, soc, comparator,
           a, b, c, d,
           ror,
           exp(ln(ror) - {Z_95} * se_log_ror)              AS ror_low,
           exp(ln(ror) + {Z_95} * se_log_ror)              AS ror_high,
           se_log_ror,
           prr,
           rf,
           continuity_applied,
           exp(ln(ror) - {Z_95} * se_log_ror) > 1          AS is_signal
    FROM stats
    ORDER BY canonical_drug, pt, comparator
""")


# Print a summary so we can check the results
print("signal_features: rows per comparator")
con.sql("""
    SELECT comparator,
           count(*)                                   AS rows_in_table,
           count(DISTINCT (canonical_drug, pt))       AS pairs,
           count(*) FILTER (WHERE continuity_applied) AS continuity_applied,
           count(*) FILTER (WHERE is_signal)          AS signals,
           round(100.0 * count(*) FILTER (WHERE is_signal) / count(*), 1) AS pct_signals
    FROM signal_features
    GROUP BY comparator ORDER BY comparator
""").show()

# Checks: each comparator's a+b must equal the drug's report count, and a, b, c, d can't
# be negative. Both should show 0.
print("Checks (both should be 0):")
con.sql("""
    SELECT count(*) FILTER (WHERE s.a + s.b <> t.n_drug)              AS wrong_a_plus_b,
           count(*) FILTER (WHERE least(s.a, s.b, s.c, s.d) < 0)       AS negative_counts
    FROM signal_features s JOIN drug_totals t USING (canonical_drug)
""").show()

# The example worked out by hand before writing this file: C1 ROR 39.02, apixaban 6.75.
print("Example: rivaroxaban x GASTROINTESTINAL HAEMORRHAGE")
con.sql("""
    SELECT comparator, a, b, c, d,
           round(ror, 2) AS ror, round(ror_low, 2) AS ror_low, round(ror_high, 2) AS ror_high,
           round(prr, 2) AS prr, round(rf, 3) AS rf, is_signal
    FROM signal_features
    WHERE canonical_drug = 'rivaroxaban' AND pt = 'GASTROINTESTINAL HAEMORRHAGE'
""").show()

print("Strongest signals against the curated universe (ranked by lower CI bound):")
con.sql("""
    SELECT canonical_drug, pt, a, round(ror, 1) AS ror, round(ror_low, 1) AS ror_low,
           round(ror_high, 1) AS ror_high, continuity_applied
    FROM signal_features
    WHERE comparator = 'curated_universe'
    ORDER BY ror_low DESC
    LIMIT 10
""").show(max_width=200)

con.close()
print(f"Saved signal_features to {DATABASE_PATH}")

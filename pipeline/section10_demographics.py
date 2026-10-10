"""
PDF Section 10 - Demographic Heterogeneity

Builds two tables and saves them in data/faers.duckdb:
    signal_features_strata:  the section 8 2x2 counts and statistics, calculated using only
                             the reports of one patient group (stratum) at a time
    demographic_features:    one row per pair x comparator with the ROR in each group and the
                             heterogeneity feature H

PDF section 10 Specifies:
- Strata: male vs female, and age < 65 vs >= 65, "where sufficiently reported".
- H = SD{ log(ROR_male), log(ROR_female), log(ROR_<65), log(ROR_>=65) }
- "Do not calculate or display subgroup estimates when counts are too small. The exact
  threshold should be pre-specified and sensitivity-tested."
- It measures whether reporting differs between groups, NOT subgroup clinical risk.

Rules we chose:
- A group is only used if the pair has at least MIN_REPORTS_PER_STRATUM reports (a) in it.
- H needs at least MIN_STRATA usable groups (a standard deviation needs 2 values).
- H uses the sample standard deviation (n - 1), like volatility in section 9.
- Calculated for all three comparators; the embedding (section 14) uses curated_universe.

Reports with unknown sex aren't in the male / female groups, and reports with unknown age
aren't in the age groups (age and sex were cleaned in section 4).

Requires sections 4, 7 and 8 to have been run first.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

MIN_REPORTS_PER_STRATUM = 3             # pre-specified minimum reports (a) for a group to be used
MIN_STRATA = 2                          # usable groups needed to calculate H
AGE_CUTOFF = 65                         # PDF: < 65 vs >= 65
SIGNAL_THRESHOLD = 1.0
CONTINUITY = 0.5
Z_95 = 1.96


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
for needed, script in [("reports", "section4_reports.py"), ("comparator_sets", "section7_comparators.py"),
                       ("signal_features", "section8_signals.py")]:
    if needed not in tables:
        raise SystemExit(f"{needed} not found - run pipeline/{script} first.")


# Which group(s) each report belongs to
# A report can be in up to two groups: one for sex and one for age
# (e.g. a 70-year-old woman is in 'female' and '65_plus').
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE report_strata AS
    SELECT report_id, sex AS stratum FROM reports WHERE sex IN ('male', 'female')
    UNION ALL
    SELECT report_id, CASE WHEN age < {AGE_CUTOFF} THEN 'under_65' ELSE '65_plus' END
    FROM reports WHERE age IS NOT NULL
""")


# Totals per group
# Same as section 8's totals, but counted inside each group.
con.execute("""
    CREATE OR REPLACE TEMP TABLE drug_stratum AS
    SELECT d.canonical_drug, d.report_id, s.stratum
    FROM report_drugs d JOIN report_strata s USING (report_id)
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE event_stratum AS
    SELECT e.pt, e.report_id, s.stratum
    FROM report_events e JOIN report_strata s USING (report_id)
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE stratum_totals AS
    SELECT stratum, count(*) AS n_stratum FROM report_strata GROUP BY stratum
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE drug_stratum_totals AS
    SELECT canonical_drug, stratum, count(*) AS n_drug FROM drug_stratum GROUP BY canonical_drug, stratum
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE outcome_stratum_totals AS
    SELECT pt, stratum, count(*) AS n_outcome FROM event_stratum GROUP BY pt, stratum
""")


# a for every eligible pair and group
# Only groups with enough reports (the PDF's "sparse strata" rule).
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE pair_stratum_a AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, ds.stratum, count(*) AS a
    FROM eligible_pairs p
    JOIN drug_stratum ds  ON ds.canonical_drug = p.canonical_drug
    JOIN event_stratum es ON es.report_id = ds.report_id AND es.stratum = ds.stratum AND es.pt = p.pt
    GROUP BY p.canonical_drug, p.drug_class, p.pt, p.soc, ds.stratum
    HAVING count(*) >= {MIN_REPORTS_PER_STRATUM}
""")


# Counts for C1, the curated universe, within each group
con.execute("""
    CREATE OR REPLACE TEMP TABLE counts_c1 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, 'curated_universe' AS comparator, p.stratum,
           p.a,
           t.n_drug - p.a                                      AS b,
           o.n_outcome - p.a                                   AS c,
           (s.n_stratum - t.n_drug) - (o.n_outcome - p.a)      AS d
    FROM pair_stratum_a p
    JOIN drug_stratum_totals t    ON t.canonical_drug = p.canonical_drug AND t.stratum = p.stratum
    JOIN outcome_stratum_totals o ON o.pt = p.pt AND o.stratum = p.stratum
    JOIN stratum_totals s         ON s.stratum = p.stratum
""")


# Counts for C2 (same class) and C3 (pairwise) within each group
# Same comparison groups as section 8 (reports with the target drug left out).
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_reports AS
    SELECT DISTINCT cs.target_drug, cs.comparator, ds.report_id, ds.stratum
    FROM comparator_sets cs
    JOIN drug_stratum ds ON ds.canonical_drug = cs.reference_drug
    WHERE cs.comparator IN ('same_class', 'pairwise')
""")
con.execute("""
    DELETE FROM group_reports g
    USING report_drugs t
    WHERE t.canonical_drug = g.target_drug AND t.report_id = g.report_id
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_stratum_sizes AS
    SELECT target_drug, comparator, stratum, count(*) AS n_group
    FROM group_reports GROUP BY target_drug, comparator, stratum
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_stratum_outcomes AS
    SELECT g.target_drug, g.comparator, g.stratum, e.pt, count(*) AS c
    FROM group_reports g
    JOIN report_events e ON e.report_id = g.report_id
    GROUP BY g.target_drug, g.comparator, g.stratum, e.pt
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE counts_c2_c3 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, s.comparator, p.stratum,
           p.a,
           t.n_drug - p.a                     AS b,
           coalesce(go.c, 0)                  AS c,
           s.n_group - coalesce(go.c, 0)      AS d
    FROM pair_stratum_a p
    JOIN drug_stratum_totals t ON t.canonical_drug = p.canonical_drug AND t.stratum = p.stratum
    JOIN group_stratum_sizes s ON s.target_drug = p.canonical_drug AND s.stratum = p.stratum
    LEFT JOIN group_stratum_outcomes go
           ON go.target_drug = p.canonical_drug AND go.comparator = s.comparator
          AND go.stratum = p.stratum AND go.pt = p.pt
""")


# Statistics per group -> signal_features_strata
# Exactly the same formulas as section 8.
con.execute(f"""
    CREATE OR REPLACE TABLE signal_features_strata AS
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
    SELECT canonical_drug, drug_class, pt, soc, comparator, stratum,
           a, b, c, d,
           ror,
           exp(ln(ror) - {Z_95} * se_log_ror)              AS ror_low,
           exp(ln(ror) + {Z_95} * se_log_ror)              AS ror_high,
           se_log_ror, prr, rf, continuity_applied,
           exp(ln(ror) - {Z_95} * se_log_ror) > {SIGNAL_THRESHOLD} AS is_signal
    FROM stats
    ORDER BY canonical_drug, pt, comparator, stratum
""")


# One row per pair x comparator (LEFT JOIN keeps every pair from signal_features).
# The four group RORs sit side by side; FILTER picks each group's row.
# H = sample standard deviation of the usable groups' log(ROR), if there are enough groups.
con.execute(f"""
    CREATE OR REPLACE TABLE demographic_features AS
    WITH per_pair AS (
        SELECT canonical_drug, pt, comparator,
               max(ror) FILTER (WHERE stratum = 'male')      AS ror_male,
               max(ror) FILTER (WHERE stratum = 'female')    AS ror_female,
               max(ror) FILTER (WHERE stratum = 'under_65')  AS ror_under_65,
               max(ror) FILTER (WHERE stratum = '65_plus')   AS ror_65_plus,
               count(*)                                      AS usable_strata,
               stddev_samp(ln(ror))                          AS sd_log_ror
        FROM signal_features_strata
        GROUP BY canonical_drug, pt, comparator
    )
    SELECT s.canonical_drug, s.drug_class, s.pt, s.soc, s.comparator,
           p.ror_male, p.ror_female, p.ror_under_65, p.ror_65_plus,
           coalesce(p.usable_strata, 0)                                          AS usable_strata,
           CASE WHEN p.usable_strata >= {MIN_STRATA} THEN p.sd_log_ror END      AS heterogeneity
    FROM signal_features s
    LEFT JOIN per_pair p
           ON p.canonical_drug = s.canonical_drug AND p.pt = s.pt AND p.comparator = s.comparator
    ORDER BY s.canonical_drug, s.pt, s.comparator
""")


# Print a summary so we can check the results
print("Reports in each group:")
con.sql("SELECT * FROM stratum_totals ORDER BY stratum").show()

print("signal_features_strata: usable (pair, group) rows per comparator")
con.sql("""
    SELECT comparator,
           count(*) FILTER (WHERE stratum = 'male')     AS male,
           count(*) FILTER (WHERE stratum = 'female')   AS female,
           count(*) FILTER (WHERE stratum = 'under_65') AS under_65,
           count(*) FILTER (WHERE stratum = '65_plus')  AS "65_plus"
    FROM signal_features_strata GROUP BY comparator ORDER BY comparator
""").show()

# Sensitivity check (PDF: the threshold should be "sensitivity-tested"):
# how many (pair, group) rows stay usable with a stricter minimum.
print("Usable (pair, group) rows at stricter minimums (curated_universe):")
con.sql("""
    SELECT count(*) FILTER (WHERE a >= 3)  AS at_least_3,
           count(*) FILTER (WHERE a >= 5)  AS at_least_5,
           count(*) FILTER (WHERE a >= 10) AS at_least_10
    FROM signal_features_strata WHERE comparator = 'curated_universe'
""").show()

print("demographic_features: pairs by number of usable groups (curated_universe)")
con.sql("""
    SELECT usable_strata, count(*) AS pairs,
           round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
    FROM demographic_features WHERE comparator = 'curated_universe'
    GROUP BY usable_strata ORDER BY usable_strata
""").show()

print("Pairs with H, per comparator:")
con.sql("""
    SELECT comparator, count(*) AS pairs, count(heterogeneity) AS with_h,
           round(100.0 * count(heterogeneity) / count(*), 1) AS pct_with_h,
           round(median(heterogeneity), 3) AS median_h
    FROM demographic_features GROUP BY comparator ORDER BY comparator
""").show()

print("Example: rivaroxaban x GASTROINTESTINAL HAEMORRHAGE (curated_universe)")
con.sql("""
    SELECT round(ror_male, 1) AS ror_male, round(ror_female, 1) AS ror_female,
           round(ror_under_65, 1) AS ror_under_65, round(ror_65_plus, 1) AS ror_65_plus,
           usable_strata, round(heterogeneity, 3) AS heterogeneity
    FROM demographic_features
    WHERE canonical_drug = 'rivaroxaban' AND pt = 'GASTROINTESTINAL HAEMORRHAGE'
      AND comparator = 'curated_universe'
""").show()

print("Highest H with all 4 groups usable and 50+ reports (curated_universe):")
con.sql("""
    SELECT f.canonical_drug, f.pt, s.a AS total_reports,
           round(f.ror_male, 1) AS male, round(f.ror_female, 1) AS female,
           round(f.ror_under_65, 1) AS under_65, round(f.ror_65_plus, 1) AS "65_plus",
           round(f.heterogeneity, 2) AS h
    FROM demographic_features f
    JOIN signal_features s USING (canonical_drug, pt, comparator)
    WHERE f.comparator = 'curated_universe' AND f.usable_strata = 4 AND s.a >= 50
    ORDER BY f.heterogeneity DESC
    LIMIT 8
""").show(max_width=200)

con.close()
print(f"Saved signal_features_strata and demographic_features to {DATABASE_PATH}")

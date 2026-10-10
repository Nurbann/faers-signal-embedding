"""
PDF Section 9 - Temporal Signal Construction

Builds two tables and saves them in data/faers.duckdb:
    signal_features_annual:  the section 8 2x2 counts and statistics, but for each calendar
                             year separately (one row per pair x comparator x eligible year)
    temporal_features:       one row per pair x comparator with the PDF's temporal features:
                             persistence (P), trend (T), volatility (V), recent_acceleration

Specifications from PDF section 9, from its temporal_features() code:
- Eligible year: the pair has at least MIN_REPORTS_PER_YEAR reports (a) that year.
- A pair needs at least MIN_ELIGIBLE_YEARS eligible years, otherwise all features are
  empty (NULL).
- persistence = share of eligible years where the signal rule is met (ROR lower CI > 1)
- trend       = slope of log(ROR) over the years (straight-line fit, like LinearRegression)
- volatility  = standard deviation of log(ROR) across eligible years (ddof=1)
- recent_acceleration = slope of the most recent years - slope of the earlier years,
  where split = max(2, eligible years // 2); empty if there are fewer than 2 earlier years

We do the same maths in SQL instead of a Python loop (345,000 pairs x comparators would
take a long time one by one). exploration/section9_check_temporal.py runs the PDF's own
temporal_features() on a sample and checks the results match.

Features are calculated for all three comparators. The embedding (section 14) uses the
curated_universe ones.

Requires sections 4, 7 and 8 to have been run first.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

# From the PDF's temporal_features(): min_count=3, and fewer than 3 eligible years -> empty.
MIN_REPORTS_PER_YEAR = 3
MIN_ELIGIBLE_YEARS = 3
SIGNAL_THRESHOLD = 1.0      # signal rule: lower CI bound above this
CONTINUITY = 0.5
Z_95 = 1.96



# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
for needed, script in [("reports", "section4_reports.py"), ("comparator_sets", "section7_comparators.py"),
                       ("signal_features", "section8_signals.py")]:
    if needed not in tables:
        raise SystemExit(f"{needed} not found - run pipeline/{script} first.")


# Yearly totals
# Same idea as section 8's totals, but per year. The year comes from the reports table.
con.execute("""
    CREATE OR REPLACE TEMP TABLE drug_year AS
    SELECT d.canonical_drug, d.report_id, r.year
    FROM report_drugs d JOIN reports r USING (report_id)
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE event_year AS
    SELECT e.pt, e.report_id, r.year
    FROM report_events e JOIN reports r USING (report_id)
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE year_totals AS
    SELECT year, count(*) AS n_year FROM reports GROUP BY year
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE drug_year_totals AS
    SELECT canonical_drug, year, count(*) AS n_drug FROM drug_year GROUP BY canonical_drug, year
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE outcome_year_totals AS
    SELECT pt, year, count(*) AS n_outcome FROM event_year GROUP BY pt, year
""")


# a for every eligible pair and year
# a = reports with the drug and the outcome in that year. Only pairs from section 6,
# and only eligible years (a >= MIN_REPORTS_PER_YEAR).
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE pair_year_a AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, dy.year, count(*) AS a
    FROM eligible_pairs p
    JOIN drug_year dy  ON dy.canonical_drug = p.canonical_drug
    JOIN event_year ey ON ey.report_id = dy.report_id AND ey.pt = p.pt
    GROUP BY p.canonical_drug, p.drug_class, p.pt, p.soc, dy.year
    HAVING count(*) >= {MIN_REPORTS_PER_YEAR}
""")


# Yearly counts for C1, the curated universe
# Same subtraction as section 8, using that year's totals.
con.execute("""
    CREATE OR REPLACE TEMP TABLE counts_c1 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, 'curated_universe' AS comparator, p.year,
           p.a,
           t.n_drug - p.a                                      AS b,
           o.n_outcome - p.a                                   AS c,
           (y.n_year - t.n_drug) - (o.n_outcome - p.a)         AS d
    FROM pair_year_a p
    JOIN drug_year_totals t    ON t.canonical_drug = p.canonical_drug AND t.year = p.year
    JOIN outcome_year_totals o ON o.pt = p.pt AND o.year = p.year
    JOIN year_totals y         ON y.year = p.year
""")


# Yearly counts for C2 (same class) and C3 (pairwise)
# Same comparison groups as section 8 (reports with the target drug left out), now
# counted per year.
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_reports AS
    SELECT DISTINCT cs.target_drug, cs.comparator, dy.report_id, dy.year
    FROM comparator_sets cs
    JOIN drug_year dy ON dy.canonical_drug = cs.reference_drug
    WHERE cs.comparator IN ('same_class', 'pairwise')
""")
con.execute("""
    DELETE FROM group_reports g
    USING report_drugs t
    WHERE t.canonical_drug = g.target_drug AND t.report_id = g.report_id
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_year_sizes AS
    SELECT target_drug, comparator, year, count(*) AS n_group
    FROM group_reports GROUP BY target_drug, comparator, year
""")
con.execute("""
    CREATE OR REPLACE TEMP TABLE group_year_outcomes AS
    SELECT g.target_drug, g.comparator, g.year, e.pt, count(*) AS c
    FROM group_reports g
    JOIN report_events e ON e.report_id = g.report_id
    GROUP BY g.target_drug, g.comparator, g.year, e.pt
""")
# A year where the comparison group has no reports at all has no group_year_sizes row,
# so that year is skipped for that comparator (there's nothing to compare against).
con.execute("""
    CREATE OR REPLACE TEMP TABLE counts_c2_c3 AS
    SELECT p.canonical_drug, p.drug_class, p.pt, p.soc, s.comparator, p.year,
           p.a,
           t.n_drug - p.a                     AS b,
           coalesce(go.c, 0)                  AS c,
           s.n_group - coalesce(go.c, 0)      AS d
    FROM pair_year_a p
    JOIN drug_year_totals t ON t.canonical_drug = p.canonical_drug AND t.year = p.year
    JOIN group_year_sizes s ON s.target_drug = p.canonical_drug AND s.year = p.year
    LEFT JOIN group_year_outcomes go
           ON go.target_drug = p.canonical_drug AND go.comparator = s.comparator
          AND go.year = p.year AND go.pt = p.pt
""")


# Yearly statistics -> signal_features_annual
# Exactly the same formulas as section 8 (continuity correction, ROR, 95% CI, PRR, RF).
con.execute(f"""
    CREATE OR REPLACE TABLE signal_features_annual AS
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
    SELECT canonical_drug, drug_class, pt, soc, comparator, year,
           a, b, c, d,
           ror,
           exp(ln(ror) - {Z_95} * se_log_ror)              AS ror_low,
           exp(ln(ror) + {Z_95} * se_log_ror)              AS ror_high,
           se_log_ror, prr, rf, continuity_applied,
           exp(ln(ror) - {Z_95} * se_log_ror) > {SIGNAL_THRESHOLD} AS is_signal
    FROM stats
    ORDER BY canonical_drug, pt, comparator, year
""")


# For every pair x comparator in signal_features, from its eligible years (oldest first):
#   year_order = 1, 2, 3, ... and n_years = how many eligible years it has
#   split      = max(2, n_years // 2)          (PDF: split = max(2, len(x)//2))
#   recent     = the last `split` years, early = the years before those
# regr_slope(y, x) = slope of the best straight line through the points (same as
# LinearRegression with one input). stddev_samp = standard deviation with ddof=1.
# The LEFT JOIN keeps every pair; pairs with too few eligible years get NULL features.
con.execute(f"""
    CREATE OR REPLACE TABLE temporal_features AS
    WITH years AS (
        SELECT canonical_drug, pt, comparator, year, ln(ror) AS log_ror, is_signal,
               row_number() OVER (PARTITION BY canonical_drug, pt, comparator ORDER BY year) AS year_order,
               count(*)     OVER (PARTITION BY canonical_drug, pt, comparator)               AS n_years
        FROM signal_features_annual
    ),
    split_years AS (
        SELECT *,
               year_order > n_years - greatest(2, n_years // 2) AS is_recent
        FROM years
    ),
    features AS (
        SELECT canonical_drug, pt, comparator,
               any_value(n_years)                                    AS eligible_years,
               avg(CASE WHEN is_signal THEN 1.0 ELSE 0.0 END)        AS persistence,
               regr_slope(log_ror, year)                             AS trend,
               stddev_samp(log_ror)                                  AS volatility,
               regr_slope(log_ror, year) FILTER (WHERE is_recent)     AS slope_recent,
               regr_slope(log_ror, year) FILTER (WHERE NOT is_recent) AS slope_early,
               count(*) FILTER (WHERE NOT is_recent)                 AS early_years
        FROM split_years
        GROUP BY canonical_drug, pt, comparator
    )
    SELECT s.canonical_drug, s.drug_class, s.pt, s.soc, s.comparator,
           coalesce(f.eligible_years, 0) AS eligible_years,
           CASE WHEN f.eligible_years >= {MIN_ELIGIBLE_YEARS} THEN f.persistence END AS persistence,
           CASE WHEN f.eligible_years >= {MIN_ELIGIBLE_YEARS} THEN f.trend END       AS trend,
           CASE WHEN f.eligible_years >= {MIN_ELIGIBLE_YEARS} THEN f.volatility END  AS volatility,
           CASE WHEN f.eligible_years >= {MIN_ELIGIBLE_YEARS} AND f.early_years >= 2
                THEN f.slope_recent - f.slope_early END                             AS recent_acceleration
    FROM signal_features s
    LEFT JOIN features f
           ON f.canonical_drug = s.canonical_drug AND f.pt = s.pt AND f.comparator = s.comparator
    ORDER BY s.canonical_drug, s.pt, s.comparator
""")


# Print a summary so we can check the results
print("signal_features_annual:")
con.sql("""
    SELECT comparator, count(*) AS pair_years, count(DISTINCT (canonical_drug, pt)) AS pairs,
           min(year) AS first_year, max(year) AS last_year,
           round(100.0 * count(*) FILTER (WHERE is_signal) / count(*), 1) AS pct_signal_years
    FROM signal_features_annual
    GROUP BY comparator ORDER BY comparator
""").show()

print("temporal_features: how many pairs have enough eligible years")
con.sql(f"""
    SELECT comparator, count(*) AS pairs,
           count(persistence)          AS with_features,
           round(100.0 * count(persistence) / count(*), 1) AS pct_with_features,
           count(recent_acceleration)  AS with_acceleration
    FROM temporal_features
    GROUP BY comparator ORDER BY comparator
""").show()

print("Feature ranges (curated_universe):")
con.sql("""
    SELECT round(avg(persistence), 2) AS mean_persistence,
           round(quantile_cont(trend, 0.05), 3) AS trend_p5, round(median(trend), 3) AS trend_median,
           round(quantile_cont(trend, 0.95), 3) AS trend_p95,
           round(median(volatility), 3) AS volatility_median, round(max(volatility), 2) AS volatility_max
    FROM temporal_features WHERE comparator = 'curated_universe'
""").show()

print("Example: rivaroxaban x GASTROINTESTINAL HAEMORRHAGE")
con.sql("""
    SELECT comparator, eligible_years, round(persistence, 2) AS persistence, round(trend, 3) AS trend,
           round(volatility, 3) AS volatility, round(recent_acceleration, 3) AS recent_acceleration
    FROM temporal_features
    WHERE canonical_drug = 'rivaroxaban' AND pt = 'GASTROINTESTINAL HAEMORRHAGE'
""").show()
con.sql("""
    SELECT year, a, round(ror, 1) AS ror, round(ror_low, 1) AS ror_low, is_signal
    FROM signal_features_annual
    WHERE canonical_drug = 'rivaroxaban' AND pt = 'GASTROINTESTINAL HAEMORRHAGE'
      AND comparator = 'curated_universe'
    ORDER BY year
""").show(max_rows=30)

con.close()
print(f"Saved signal_features_annual and temporal_features to {DATABASE_PATH}")

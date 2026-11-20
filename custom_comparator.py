"""
Live pairwise comparison against ANY drug, for app.py (PDF section 7: the pairwise
comparator is "selected by the analyst").

The pipeline only precomputes one pairwise comparator per drug, the pairwise_comparator in
reference/medications.csv. When the user picks a different drug in the app, this file
calculates that comparison on the spot from data/faers.duckdb, using exactly the same rules:

- pooled():  like pipeline/section8_signals.py (all years together)
- annual():  like pipeline/section9_temporal.py (one row per eligible year)
- Every count is distinct reports.
- Reports that also have the target drug as a suspect are left out of the comparison group,
  so no report is on both sides of the 2x2 table.
- If any of a, b, c, d is 0, 0.5 is added to all four before ROR / CI / PRR.
- A year is used only if the pair has at least MIN_REPORTS_PER_YEAR reports that year AND the
  comparison drug has reports that year (otherwise there is nothing to compare against).

- subgroups(): the ROR within patient groups (male, female, and age bands), like
  pipeline/section10_demographics.py but with any age bands, e.g. under 21 / 21-64 / 65+.

These custom comparisons are for exploring only. The embedding's robustness score (R) keeps
using the comparator from medications.csv, so every pair is scored the same way.

Each call opens the database read-only and closes it straight away, so the app doesn't keep
data/faers.duckdb locked while run_pipeline.py is rebuilding it.
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

CONTINUITY = 0.5            # same as sections 8 and 9
Z_95 = 1.96
MIN_REPORTS_PER_YEAR = 3    # same as section 9
MIN_REPORTS_PER_STRATUM = 3 # same as section 10
DEFAULT_AGE_CUTS = (21, 65) # under 21 / 21-64 / 65 and over


def add_stats(t):
    """ROR, 95% CI, PRR, RF, continuity flag and signal flag for a table with a, b, c, d
    columns. The same formulas as the SQL in sections 8 and 9."""
    t = t.copy()
    a, b, c, d = (t[k].astype(float).to_numpy() for k in "abcd")
    zero = np.minimum.reduce([a, b, c, d]) == 0
    k = np.where(zero, CONTINUITY, 0.0)
    A, B, C, D = a + k, b + k, c + k, d + k
    with np.errstate(divide="ignore", invalid="ignore"):
        ror = (A * D) / (B * C)
        se = np.sqrt(1 / A + 1 / B + 1 / C + 1 / D)
        t["ror"] = ror
        t["ror_low"] = np.exp(np.log(ror) - Z_95 * se)
        t["ror_high"] = np.exp(np.log(ror) + Z_95 * se)
        t["se_log_ror"] = se
        t["prr"] = (A / (A + B)) / (C / (C + D))
        t["rf"] = a / (a + b)
    t["continuity_applied"] = zero
    t["is_signal"] = t["ror_low"] > 1
    return t


# The three report sets every query needs. $drug = target drug, $comp = comparison drug,
# $pt = outcome. NOT IN removes reports that also have the target drug (section 7's rule).
_SETS = """
    target  AS (SELECT DISTINCT d.report_id, r.year
                FROM report_drugs d JOIN reports r USING (report_id)
                WHERE d.canonical_drug = $drug),
    grp     AS (SELECT DISTINCT d.report_id, r.year
                FROM report_drugs d JOIN reports r USING (report_id)
                WHERE d.canonical_drug = $comp
                  AND d.report_id NOT IN (SELECT report_id FROM target)),
    outcome AS (SELECT DISTINCT report_id FROM report_events WHERE pt = $pt)
"""


def pooled(db_path, drug, pt, comparator):
    """All years together. Returns a one-row DataFrame (a, b, c, d and the statistics),
    or None if the comparison drug has no reports outside the target drug's reports."""
    sql = f"""
        WITH {_SETS},
        t AS (SELECT count(*) AS n_drug, count(o.report_id) AS a
              FROM target LEFT JOIN outcome o ON o.report_id = target.report_id),
        g AS (SELECT count(*) AS n_group, count(o.report_id) AS c
              FROM grp LEFT JOIN outcome o ON o.report_id = grp.report_id)
        SELECT t.a, t.n_drug - t.a AS b, g.c, g.n_group - g.c AS d, g.n_group
        FROM t, g
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(sql, {"drug": drug, "comp": comparator, "pt": pt}).df()
    finally:
        con.close()
    if row.empty or int(row["n_group"].iloc[0]) == 0:
        return None
    return add_stats(row.drop(columns="n_group"))


def annual(db_path, drug, pt, comparator, min_reports_per_year=MIN_REPORTS_PER_YEAR):
    """One row per eligible year (columns year, a, b, c, d and the statistics), the same
    years section 9 would keep. Empty DataFrame if there are none."""
    sql = f"""
        WITH {_SETS},
        t AS (SELECT target.year, count(*) AS n_drug, count(o.report_id) AS a
              FROM target LEFT JOIN outcome o ON o.report_id = target.report_id
              GROUP BY target.year),
        g AS (SELECT grp.year, count(*) AS n_group, count(o.report_id) AS c
              FROM grp LEFT JOIN outcome o ON o.report_id = grp.report_id
              GROUP BY grp.year)
        SELECT t.year, t.a, t.n_drug - t.a AS b, g.c, g.n_group - g.c AS d
        FROM t JOIN g ON g.year = t.year            -- years with no comparison reports are skipped
        WHERE t.year IS NOT NULL AND t.a >= $min
        ORDER BY t.year
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute(sql, {"drug": drug, "comp": comparator, "pt": pt,
                                 "min": min_reports_per_year}).df()
    finally:
        con.close()
    if rows.empty:
        return rows
    return add_stats(rows)


def age_band_labels(age_cuts=DEFAULT_AGE_CUTS):
    """Stratum names for the age bands, youngest first, e.g. (21, 65) ->
    ['under_21', '21_to_64', '65_plus']. Ages are whole years as reported."""
    cuts = sorted(age_cuts)
    labels = [f"under_{cuts[0]}"]
    labels += [f"{lo}_to_{hi - 1}" for lo, hi in zip(cuts, cuts[1:])]
    labels.append(f"{cuts[-1]}_plus")
    return labels


def subgroups(db_path, drug, pt, reference_drugs=None, age_cuts=DEFAULT_AGE_CUTS,
              min_reports=MIN_REPORTS_PER_STRATUM):
    """ROR for drug x pt within each patient group, plus 'all' (every report, the baseline).

    reference_drugs: None for the curated universe (every other report in the data), or a
    list of drugs for same-class / pairwise. Reports that also have the target drug are left
    out of the comparison group, as in sections 8 and 10.

    Groups, as in section 10 (sex and age were cleaned in section 4):
    - 'male', 'female': reports with unknown sex are in neither.
    - one band per age range from age_cuts: reports with unknown age are in none.
      A report is in one sex group and one age group (a 70-year-old woman: female, 65_plus).

    Returns one row per group with columns stratum, a, b, c, d, the statistics, and
    'too_few' = True when a < min_reports (section 10's rule: those groups get no ROR, which
    the app shows as "too few reports" instead of drawing them). Groups with no reports for
    the drug or no comparison reports are left out.
    """
    cuts = sorted(age_cuts)
    labels = age_band_labels(cuts)
    age_case = "CASE " + " ".join(f"WHEN age < {c} THEN '{l}'" for c, l in zip(cuts, labels)) \
               + f" ELSE '{labels[-1]}' END"

    if reference_drugs is None:   # curated universe: every report not mentioning the target drug
        ref_sql = "SELECT report_id FROM reports WHERE report_id NOT IN (SELECT report_id FROM target)"
    else:
        ref_sql = """SELECT DISTINCT report_id FROM report_drugs
                     WHERE canonical_drug IN (SELECT unnest($refs))
                       AND report_id NOT IN (SELECT report_id FROM target)"""

    sql = f"""
        WITH target  AS (SELECT DISTINCT report_id FROM report_drugs WHERE canonical_drug = $drug),
             outcome AS (SELECT DISTINCT report_id FROM report_events WHERE pt = $pt),
             ref     AS ({ref_sql}),
             strata  AS (SELECT report_id, 'all' AS stratum FROM reports
                         UNION ALL
                         SELECT report_id, sex FROM reports WHERE sex IN ('male', 'female')
                         UNION ALL
                         SELECT report_id, {age_case} FROM reports WHERE age IS NOT NULL),
             t AS (SELECT s.stratum, count(*) AS n_drug, count(o.report_id) AS a
                   FROM target JOIN strata s USING (report_id)
                   LEFT JOIN outcome o USING (report_id) GROUP BY s.stratum),
             g AS (SELECT s.stratum, count(*) AS n_group, count(o.report_id) AS c
                   FROM ref JOIN strata s USING (report_id)
                   LEFT JOIN outcome o USING (report_id) GROUP BY s.stratum)
        SELECT t.stratum, t.a, t.n_drug - t.a AS b, g.c, g.n_group - g.c AS d
        FROM t JOIN g USING (stratum)
    """
    params = {"drug": drug, "pt": pt}
    if reference_drugs is not None:
        params["refs"] = list(reference_drugs)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute(sql, params).df()
    finally:
        con.close()
    if rows.empty:
        return rows
    rows = add_stats(rows)
    rows["too_few"] = rows["a"] < min_reports
    rows.loc[rows["too_few"], ["ror", "ror_low", "ror_high", "prr"]] = np.nan
    rows.loc[rows["too_few"], "is_signal"] = False
    order = {s: i for i, s in enumerate(["all", "male", "female"] + labels)}
    return rows.sort_values("stratum", key=lambda s: s.map(order)).reset_index(drop=True)


def reference_drugs_for(db_path, drug, comparator):
    """The comparison drugs the pipeline uses for drug under 'same_class' or 'pairwise'
    (from the comparator_sets table, section 7). Empty list if there are none."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return [r[0] for r in con.execute(
            "SELECT reference_drug FROM comparator_sets WHERE target_drug = ? AND comparator = ? ORDER BY 1",
            [drug, comparator]).fetchall()]
    finally:
        con.close()


def year_profile(db_path, drug, pt, year, age_cuts=DEFAULT_AGE_CUTS):
    """Who the reports came from in one year, for the app's click-a-year breakdown.

    Compares two sets of reports in that year (same report-year and suspect-drug rules as
    section 9, so n_event for 'Total' equals cell a of signal_features_annual):
      n_event = reports with the drug AND the outcome
      n_drug  = all reports with the drug
    One row per group: dimension ('Sex', 'Age', 'Outcome', 'Reporter', 'Total'), group, n_event,
    n_drug. Sex, Age and Reporter groups include 'unknown', so each adds up to the total.
    Outcome rows count reports flagged serious / hospitalised / died; a report can be in
    several, so those don't add up to the total.
    """
    cuts = sorted(age_cuts)
    names = ["Under " + str(cuts[0])] + [f"{lo}–{hi - 1}" for lo, hi in zip(cuts, cuts[1:])] + [f"{cuts[-1]} and over"]
    age_case = "CASE WHEN age IS NULL THEN 'Unknown' " + " ".join(
        f"WHEN age < {c} THEN '{n}'" for c, n in zip(cuts, names)) + f" ELSE '{names[-1]}' END"
    sql = f"""
        WITH drug_reports AS (
                 SELECT r.* FROM reports r
                 WHERE r.year = $year
                   AND r.report_id IN (SELECT report_id FROM report_drugs WHERE canonical_drug = $drug)),
             with_event AS (SELECT DISTINCT report_id FROM report_events WHERE pt = $pt),
             x AS (SELECT d.*, w.report_id IS NOT NULL AS has_event
                   FROM drug_reports d LEFT JOIN with_event w USING (report_id))
        SELECT 'Total' AS dimension, 'All reports' AS "group", 0 AS ord,
               count(*) FILTER (WHERE has_event) AS n_event, count(*) AS n_drug FROM x
        UNION ALL
        SELECT 'Sex', CASE sex WHEN 'male' THEN 'Male' WHEN 'female' THEN 'Female' ELSE 'Unknown' END,
               CASE sex WHEN 'male' THEN 1 WHEN 'female' THEN 2 ELSE 3 END,
               count(*) FILTER (WHERE has_event), count(*) FROM x GROUP BY 2, 3
        UNION ALL
        SELECT 'Age', {age_case}, CASE WHEN age IS NULL THEN 99 ELSE {' + '.join(f'(age >= {c})::INT' for c in cuts)} END,
               count(*) FILTER (WHERE has_event), count(*) FROM x GROUP BY 2, 3
        UNION ALL
        SELECT 'Outcome', 'Serious', 1, count(*) FILTER (WHERE has_event AND serious), count(*) FILTER (WHERE serious) FROM x
        UNION ALL
        SELECT 'Outcome', 'Hospitalised', 2, count(*) FILTER (WHERE has_event AND hospitalization), count(*) FILTER (WHERE hospitalization) FROM x
        UNION ALL
        SELECT 'Outcome', 'Died', 3, count(*) FILTER (WHERE has_event AND death), count(*) FILTER (WHERE death) FROM x
        UNION ALL
        SELECT 'Reporter', coalesce(reporter_type, 'unknown'), CASE WHEN reporter_type IS NULL THEN 99 ELSE 1 END,
               count(*) FILTER (WHERE has_event), count(*) FROM x GROUP BY 2, 3
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        out = con.execute(sql, {"drug": drug, "pt": pt, "year": int(year)}).df()
    finally:
        con.close()
    dim_order = {"Total": 0, "Sex": 1, "Age": 2, "Outcome": 3, "Reporter": 4}
    out = out.assign(_d=out["dimension"].map(dim_order)).sort_values(["_d", "ord", "group"]).drop(columns=["_d", "ord"])
    return out.reset_index(drop=True)

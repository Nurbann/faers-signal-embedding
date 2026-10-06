"""
PDF Section 4 - Deduplication and Case-Version Handling

Builds the reports table (PDF section 2.1) and saves it in data/faers.duckdb:
    reports:   one row per report, with its date, age, sex, country, reporter type
               and seriousness.

Deduplication provenance (PDF section 4: "If the user-provided CSV has already been
deduplicated upstream, the platform should record that provenance rather than silently
deduplicating again."):
- Our data comes from openFDA. Its documentation (open.fda.gov/fields/drugevent.yaml)
  says the Safetyreport ID is the case ID, and that "openFDA only shows the most recent
  version" of each report. So the PDF's case-version deduplication (keep the latest
  version of each case) was already done upstream, and we don't redo it.
- Our file has no CASEID / PRIMARYID / version columns, so it couldn't be redone anyway.
- FDA deletion lists (PDF 4.1 step 5) only apply when rebuilding from FDA's raw quarterly
  files, which we don't use.
- Checked in exploration/section4_check_duplicates.py: each report ID has one year, and
  there's no sign of cases copied between the old AERS and new FAERS systems.
- Limitation: about 0.05% of reports are identical to another report under a different ID
  (possibly the same patient reported by two sources). Without a case ID they can't be
  told apart from different patients, so they're kept.

Requires pipeline/section3_drugs.py to have been run first (uses report_drugs).
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
CSV_PATH = REPO_PATH / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"


#Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
if "report_drugs" not in tables:
    raise SystemExit("report_drugs not found - run pipeline/section3_drugs.py first.")

REQUIRED_COLUMNS = [
    "Safetyreport ID",
    "Receive date",
    "report_year",
    "Patient Age",
    "Patient Sex",
    "Occur Country",
    "Primary Source Qualification",
    "Serious",
    "Outcome",
    "Report Type",
]
csv_columns = con.sql(f"""
    SELECT * FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true) LIMIT 0
""").columns
missing = [col for col in REQUIRED_COLUMNS if col not in csv_columns]
if missing:
    raise SystemExit(f"The CSV is missing required columns: {missing}")


# Load the report columns
# Only reports in report_drugs (at least one of our 55 drugs as a suspect).
# The other reports are about none of our drugs and are never used.
# TRY_CAST turns text into a number, or NULL if it isn't one (e.g. the literal "None").
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE report_rows AS
    SELECT "Safetyreport ID"                       AS report_id,
           "Receive date"                          AS receive_date,
           TRY_CAST(report_year AS INTEGER)        AS year,
           TRY_CAST("Patient Age" AS DOUBLE)       AS age,
           "Patient Sex"                           AS sex,
           "Occur Country"                         AS country,
           "Primary Source Qualification"          AS reporter_code,
           "Serious"                               AS serious_code,
           "Outcome"                               AS outcome,
           "Report Type"                           AS report_type_code
    FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
    WHERE "Safetyreport ID" IN (SELECT DISTINCT report_id FROM report_drugs)
""")

# Making it one row per report
# A report takes up one row per drug, and its report details are copied onto each row.
# Rule: if a report's rows disagree on a value (2+ different non-blank values), we can't
# tell which is right, so the value becomes unknown (NULL). Otherwise we keep it.
# count(DISTINCT x) ignores blanks, and any_value(x) picks a non-blank value.
def one_value(column):
    return f"CASE WHEN count(DISTINCT {column}) = 1 THEN any_value({column}) END"

def disagrees(column):
    return f"count(DISTINCT {column}) > 1"

con.execute(f"""
    CREATE OR REPLACE TEMP TABLE report_one_row AS
    SELECT report_id,
           {one_value('receive_date')}      AS receive_date,
           {one_value('year')}              AS year,
           {one_value('age')}               AS age,
           {one_value('sex')}               AS sex,
           {one_value('country')}           AS country,
           {one_value('reporter_code')}     AS reporter_code,
           {one_value('serious_code')}      AS serious_code,
           {one_value('outcome')}           AS outcome,
           {one_value('report_type_code')}  AS report_type_code,
           -- kept only for the summary at the end
           {disagrees('receive_date')}      AS date_disagrees,
           {disagrees('age')}               AS age_disagrees,
           {disagrees('sex')}               AS sex_disagrees,
           {disagrees('country')}           AS country_disagrees,
           {disagrees('reporter_code')}     AS reporter_disagrees,
           {disagrees('serious_code')}      AS serious_disagrees,
           {disagrees('outcome')}           AS outcome_disagrees
    FROM report_rows
    GROUP BY report_id
""")

# Building the reports table with readable values
# ---------------------------------------------------------------------------
# Code meanings are from openFDA (open.fda.gov/fields/drugevent.yaml).
# - receive_date: "20051219" text -> a real date (date FDA first received the report)
# - age: values over 120 become unknown. There's no age-unit column, and these are
#   mostly ages in days or months (e.g. 23,000), so converting them would be a guess.
# - sex: 1 = male, 2 = female. 0 ("unknown") and blank both become unknown.
# - death / hospitalization: read from the Outcome text (e.g. "Hospitalization / Death").
# - report_type is kept so study reports can be filtered out later if needed.
# ---------------------------------------------------------------------------
con.execute("""
    CREATE OR REPLACE TABLE reports AS
    SELECT report_id,
           TRY_CAST(strptime(receive_date, '%Y%m%d') AS DATE)  AS receive_date,
           year,
           CASE WHEN age <= 120 THEN age END                   AS age,
           CASE sex WHEN '1' THEN 'male' WHEN '2' THEN 'female' END AS sex,
           country,
           CASE reporter_code WHEN '1' THEN 'physician'
                              WHEN '2' THEN 'pharmacist'
                              WHEN '3' THEN 'other health professional'
                              WHEN '4' THEN 'lawyer'
                              WHEN '5' THEN 'consumer' END    AS reporter_type,
           CASE serious_code WHEN '1' THEN true WHEN '2' THEN false END AS serious,
           contains(outcome, 'Death')                          AS death,
           contains(outcome, 'Hospitalization')                AS hospitalization,
           CASE report_type_code WHEN '1' THEN 'spontaneous'
                                 WHEN '2' THEN 'study'
                                 WHEN '3' THEN 'other'
                                 WHEN '4' THEN 'not available' END AS report_type
    FROM report_one_row
    ORDER BY report_id
""")



# Print a summary so we can check the results
print("reports:")
con.sql("""
    SELECT count(*)                                           AS rows_in_table,
           count(DISTINCT report_id)                          AS distinct_reports,
           (SELECT count(DISTINCT report_id) FROM report_drugs) AS reports_in_report_drugs,
           min(year)                                          AS first_year,
           max(year)                                          AS last_year
    FROM reports
""").show()

print("How complete each column is (% of reports with a value):")
con.sql("""
    SELECT round(100.0 * count(receive_date)    / count(*), 1) AS receive_date,
           round(100.0 * count(year)            / count(*), 1) AS year,
           round(100.0 * count(age)             / count(*), 1) AS age,
           round(100.0 * count(sex)             / count(*), 1) AS sex,
           round(100.0 * count(country)         / count(*), 1) AS country,
           round(100.0 * count(reporter_type)   / count(*), 1) AS reporter_type,
           round(100.0 * count(serious)         / count(*), 1) AS serious,
           round(100.0 * count(death)           / count(*), 1) AS death,
           round(100.0 * count(report_type)     / count(*), 1) AS report_type
    FROM reports
""").show()

print("Values set to unknown because a report's rows disagreed:")
con.sql("""
    SELECT count(*) FILTER (WHERE date_disagrees)     AS receive_date,
           count(*) FILTER (WHERE age_disagrees)      AS age,
           count(*) FILTER (WHERE sex_disagrees)      AS sex,
           count(*) FILTER (WHERE country_disagrees)  AS country,
           count(*) FILTER (WHERE reporter_disagrees) AS reporter_type,
           count(*) FILTER (WHERE serious_disagrees)  AS serious,
           count(*) FILTER (WHERE outcome_disagrees)  AS outcome
    FROM report_one_row
""").show()

print("Ages over 120 set to unknown:")
con.sql("SELECT count(*) AS reports FROM report_one_row WHERE age > 120").show()

print("Sex and report type:")
con.sql("SELECT coalesce(sex, 'unknown') AS sex, count(*) AS reports FROM reports GROUP BY 1 ORDER BY 2 DESC").show()
con.sql("SELECT coalesce(report_type, 'unknown') AS report_type, count(*) AS reports FROM reports GROUP BY 1 ORDER BY 2 DESC").show()

con.close()
print(f"Saved reports to {DATABASE_PATH}")

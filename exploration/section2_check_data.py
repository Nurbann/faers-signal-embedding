"""
PDF Section 2 - Input Data Model

Checks whether our raw FAERS file contains the fields the PDF says we need,
and how complete each one is.


Findings:
- 8,452,042 rows but only 3,999,131 reports. The file has one row per drug in a
  report, so we always count distinct reports, not rows.

- The same drug can be listed more than once in a report (addressed in section 4).

- All reactions for a report are packed into one Reactions cell, separated
  by " / " (will be split apart in section 5).

- Every field the PDF marks as Required is in the file and 100% filled.

- case_id is not in the file, so the PDF's section 4 deduplication can't be done
  the way it describes.

- Age is filled in for 68.1% of reports and sex for 92.0%, so section 10 can only
  use those reports.

- 536,808 rows have a blank Role_Code but Drug Characterization = 1 (suspect).
  So we use Drug Characterization to decide which drugs are suspect (section 3).


Code Meanings:
Some columns store numbers or letters instead of words. These are what they mean
(from openFDA: open.fda.gov/fields/drugevent.yaml, unless noted otherwise).

Patient Sex:
  1 = Male, 2 = Female, 0 = Unknown, blank = not reported
  (Also checked against our data: male-only reactions like prostate cancer are
  almost all 1, female-only reactions like ovarian cancer are almost all 2.)

Serious:
  1 = Serious (death, life-threatening, hospitalization, disability,
      congenital anomaly, or other serious condition)
  2 = Not serious

Primary Source Qualification (who sent the report):
  1 = Physician, 2 = Pharmacist, 3 = Other health professional,
  4 = Lawyer, 5 = Consumer or non-health professional


Drug Roles:
Our file has two columns that say what role each drug played in a report.
They mostly say the same thing in different ways (letters vs numbers), which is
why we compare them in the last query of this file.

Role_Code (letters) - from the FDA's FAERS quarterly data documentation:
  PS = Primary Suspect: the drug the reporter thinks most likely caused the reaction
       (only one drug per report can be PS)
  SS = Secondary Suspect: another drug the reporter thinks may have caused it
  C  = Concomitant: the patient was also taking it, but it isn't suspected
  I  = Interacting: the reporter thinks it interacted with a suspect drug
  blank = not filled in

Drug Characterization (numbers) - from openFDA (open.fda.gov/fields/drugevent.yaml):
  1 = Suspect: the reporter considered the drug to be the cause
      (covers both PS and SS; it doesn't say which)
  2 = Concomitant: taken along with the suspect drug
  3 = Interacting: considered to have interacted with the suspect drug
  4 = Drug not administered (not in the openFDA docs; defined in the ICH E2B
      reporting standard. Only 41 rows in our file)
"""

# Required Libraries:
from pathlib import Path
import duckdb

# Set Path for our raw data file.
CSV_PATH = Path(__file__).parent.parent / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"

# Starts an empty duckdb database in-memory.
# duckdb allows us to run sql queries on our CSV file.
con = duckdb.connect()

# Read CSV and copies all of it into a table called raw.
con.execute(f"""
    CREATE TABLE raw AS
    SELECT * FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
""")

print("Columns in our file:")
print(con.sql("SELECT * FROM raw LIMIT 0").columns)

# Count rows vs distinct reports.
# Each report is an instance where a patient took a drug and had an adverse reaction.
# We did this to check if each row was a unique report, but we found that some reports have
# multiple rows (e.g., if a patient took multiple drugs or had multiple reactions).
# So moving forward we'll count distinct reports instead of rows.
con.sql("""
    SELECT count(*)                            AS total_rows,
           count(DISTINCT "Safetyreport ID")   AS distinct_reports
    FROM raw
""").show()

# Look at an example report that has multiple rows, to see what the rows look like.
example_id = con.sql("""
    SELECT "Safetyreport ID" FROM raw
    GROUP BY 1 HAVING count(*) = 3
    LIMIT 1
""").fetchone()[0]

print(f"All rows for report {example_id}:")
con.sql(f"""
    SELECT "Safetyreport ID", report_year, "Generic Name (Cleaned)",
           "Drug Characterization", Reactions
    FROM raw
    WHERE "Safetyreport ID" = '{example_id}'
""").show(max_width=250)

# Matches our column names to the PDF's field names in section 2.
# Left side: field name from the PDF's table in section 2.
# Right side: the column in our file that holds it (None = we don't have it).
PDF_FIELDS = {
    "report_id":       "Safetyreport ID",
    "case_id":         None,
    "drug_name_raw":   "Medicinalproduct",
    "drug_role":       "Drug Characterization",
    "event_pt_raw":    "Reactions",
    "event_soc":       "SOC",
    "report_date":     "report_year",
    "age":             "Patient Age",
    "sex":             "Patient Sex",
    "country":         "Occur Country",
    "reporter_type":   "Primary Source Qualification",
    "serious":         "Serious",
    "death":           "Outcome",
    "hospitalization": "Outcome",
    "indication":      "Drug Indication",
}

# Check how complete each field is in our file.
# Basically is it filled in for every report or missing for alot of reports?
# Counted in reports (not rows), since one report can take up several rows.
total_reports = con.sql('SELECT count(DISTINCT "Safetyreport ID") FROM raw').fetchone()[0]

print("PDF field        -> our column                      % of reports filled")
for pdf_field, column in PDF_FIELDS.items():
    if column is None:
        print(f"{pdf_field:16} -> NOT IN OUR FILE")
        continue
    filled_reports = con.sql(f"""
        SELECT count(DISTINCT "Safetyreport ID")
        FROM raw
        WHERE "{column}" IS NOT NULL
    """).fetchone()[0]
    percent = 100.0 * filled_reports / total_reports
    print(f"{pdf_field:16} -> {column:32} {percent:5.1f}%")

# What does each coded column contain?
# We can't use a column until we know what each of the possible values are.
# Such as for Sex, Male = 1, Female = 2, and Unknown = 0 as per FDA's documentation on openFDA.
for column in ["Patient Sex", "Serious", "Primary Source Qualification"]:
    print(f"Values in '{column}' (counted in reports):")
    con.sql(f"""
        SELECT "{column}" AS value, count(DISTINCT "Safetyreport ID") AS reports
        FROM raw
        GROUP BY 1
        ORDER BY 2 DESC
    """).show()

# Counting total number of each role code, and how many rows have each drug characterization.
print("Role_Code vs Drug Characterization (counted in rows):")
con.sql("""
    SELECT Role_Code, "Drug Characterization", count(*) AS num_rows
    FROM raw
    GROUP BY ALL
    ORDER BY num_rows DESC
""").show()
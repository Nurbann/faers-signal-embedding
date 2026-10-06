"""
PDF Section 4 - Deduplication and Case-Version Handling (checks)

The PDF says to keep only the latest version of each FAERS case, using the CASEID,
PRIMARYID and FDA date columns. It also says: "If the user-provided CSV has already
been deduplicated upstream, the platform should record that provenance rather than
silently deduplicating again."

Our file has no case ID column, but openFDA (where the data comes from) documents:
  - safetyreportid (our "Safetyreport ID") is "also known as the case report number
    or case ID"
  - "openFDA only shows the most recent version" of each report
  - receivedate is the "date that the report was first received by FDA"
  (source: open.fda.gov/fields/drugevent.yaml)

So the case-version deduplication was already done upstream. This script checks that
our data agrees, and looks for the same case appearing under different IDs.
It only prints results, it doesn't change anything.

Findings (October 2026):
- No column marks cases, versions or duplicates (the only matches are
  "Primary Source Country" and "Primary Source Qualification").
- Every report ID has exactly one year; only 4 of 3,999,131 have two receive dates.
  This agrees with openFDA keeping one (the latest) version per case.
- 66,402 reports (1.66%) are identical to another report with a different ID. Most
  have no age or weight, and the biggest groups are mass submissions for different
  patients (e.g. 423 levofloxacin "Tendon injury" reports on one day in 2015, around
  the fluoroquinolone lawsuits). These are not duplicates of one case.
- Only 1,910 (0.05%) are identical AND have age, sex and weight filled in. These may
  be the same patient reported by two sources (e.g. doctor and drug company).
  Without a case ID they can't be told apart from different patients, so we keep them
  and record this as a limitation.
- No group mixes old AERS and new FAERS IDs, so there's no sign of cases being
  copied when FDA switched systems in 2012.
"""

from pathlib import Path
import duckdb

CSV_PATH = Path(__file__).parent.parent / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"

con = duckdb.connect()


# Checking if there is a column that marks cases, versions or duplicates. 
# The PDF says to use the CASEID, PRIMARYID and FDA date columns, but our file has no case ID column.
columns = con.sql(f"SELECT * FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true) LIMIT 0").columns
keywords = ["case", "version", "dup", "primary", "isr", "receipt"]
print("Columns whose name mentions case / version / duplicate / primary / isr / receipt:")
print([col for col in columns if any(word in col.lower() for word in keywords)])


# Getting one row per report ID, with all the information that describes it.
# any_value() picks one value from the report's rows (they're almost always the same).
# drugs = all of the report's drugs joined into one text, in alphabetical order, so two
# reports with the same drugs get exactly the same text.
con.execute(f"""
    CREATE TABLE report_content AS
    SELECT "Safetyreport ID"                       AS report_id,
           count(DISTINCT "Receive date")          AS n_receive_dates,
           count(DISTINCT report_year)             AS n_years,
           any_value("Receive date")               AS receive_date,
           any_value("Patient Age")                AS age,
           any_value("Patient Sex")                AS sex,
           any_value("Patient Weight")             AS weight,
           any_value("Occur Country")              AS country,
           any_value("Report Country")             AS report_country,
           any_value(Reactions)                    AS reactions,
           any_value(Outcome)                      AS outcome,
           string_agg(DISTINCT "Generic Name (Cleaned)", ' | '
                      ORDER BY "Generic Name (Cleaned)") AS drugs,
           any_value(Other_Suspect_Drugs)          AS other_suspect_drugs,
           any_value(Other_Concomitant_Drugs)      AS other_concomitant_drugs,
           CASE WHEN "Safetyreport ID" LIKE '%-%' THEN 'old AERS (before 2012)'
                ELSE 'FAERS' END                   AS id_system
    FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
    GROUP BY "Safetyreport ID"
""")


# Checking if each report ID has exactly one receive date and one year, 
# If old versions of a case were mixed in under the same ID, its rows would show different dates.
print("Report IDs with more than one receive date or year:")
con.sql("""
    SELECT count(*)                                  AS total_reports,
           count(*) FILTER (WHERE n_receive_dates > 1) AS ids_with_2plus_dates,
           count(*) FILTER (WHERE n_years > 1)         AS ids_with_2plus_years
    FROM report_content
""").show()


# Group reports that match on everything we know about them, including the other
# drugs the patient was taking (Other_Suspect_Drugs / Other_Concomitant_Drugs). 
# A group of 2+ reports could be the same patient reported twice (e.g. by the doctor AND the drug company),
# or different patients whose reports just have very little information.
con.execute("""
    CREATE TABLE identical_groups AS
    SELECT receive_date, age, sex, weight, country, report_country, reactions, outcome, drugs,
           other_suspect_drugs, other_concomitant_drugs,
           count(*)                                              AS n_reports,
           count(*) FILTER (WHERE id_system = 'FAERS')           AS n_faers_ids,
           count(*) FILTER (WHERE id_system <> 'FAERS')          AS n_old_ids
    FROM report_content
    GROUP BY receive_date, age, sex, weight, country, report_country, reactions, outcome, drugs,
             other_suspect_drugs, other_concomitant_drugs
    HAVING count(*) > 1
""")





# "extra copies" are reports beyond the first one in each group.
print("Different report IDs with identical content:")
con.sql("""
    SELECT 'identical in every field' AS which_groups,
           count(*) AS groups, sum(n_reports) - count(*) AS extra_copies,
           round(100.0 * (sum(n_reports) - count(*)) / (SELECT count(*) FROM report_content), 2)
               AS pct_of_all_reports
    FROM identical_groups
    UNION ALL
    SELECT '...and age, sex and weight all filled in',
           count(*), sum(n_reports) - count(*),
           round(100.0 * (sum(n_reports) - count(*)) / (SELECT count(*) FROM report_content), 2)
    FROM identical_groups
    WHERE age IS NOT NULL AND sex IS NOT NULL AND weight IS NOT NULL
""").show(max_width=200)

# If the 2012 switch from the old AERS system to FAERS had copied cases, some groups
# would contain both an old-style ID (e.g. 4860330-6) and a new one.
print("Groups mixing old AERS and new FAERS IDs:")
con.sql("SELECT count(*) AS groups FROM identical_groups WHERE n_faers_ids > 0 AND n_old_ids > 0").show()

# The biggest groups: mass submissions (e.g. lawsuits) with almost no patient details.
print("Biggest groups of identical reports:")
con.sql("""
    SELECT n_reports, receive_date, age, sex, country, left(reactions, 40) AS reactions, drugs
    FROM identical_groups
    ORDER BY n_reports DESC
    LIMIT 8
""").show(max_width=200)

# Groups with full patient details: the likeliest real duplicates.
print("Examples with age, sex and weight filled in:")
con.sql("""
    SELECT n_reports, receive_date, age, sex, weight, country, left(reactions, 40) AS reactions,
           left(drugs, 35) AS drugs
    FROM identical_groups
    WHERE age IS NOT NULL AND sex IS NOT NULL AND weight IS NOT NULL
    ORDER BY n_reports DESC, receive_date
    LIMIT 8
""").show(max_width=200)

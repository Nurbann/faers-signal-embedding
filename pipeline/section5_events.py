"""
PDF Section 5 - Adverse-Event Standardization

Builds two tables and saves them in data/faers.duckdb:
    report_events:     one row for each reaction (MedDRA Preferred Term) in each report,
                       with its System Organ Class (SOC)
    event_dictionary:  every reaction term as written in the reports, its cleaned PT
                       and its SOC (PDF Section 5: "store the original reported reaction term")

MedDRA notes (PDF Section 5):
- The Reactions column already holds MedDRA Preferred Terms (coded when the reports
  came into FAERS), so no dictionary lookup is needed to get to PT level.
- We don't have the MedDRA dictionary, so standardizing is text only: uppercase,
  tidy spaces. Old terms are not updated to newer names (no historical-term
  harmonization), so there's only the original and cleaned term to keep.
- MedDRA version: as reported at the time (2004-2025), version not given by openFDA.
- SOC "NA" (83 PTs, mostly newer terms) is stored as unknown.

Requires pipeline/section4_reports.py to have been run first (uses reports).
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
CSV_PATH = REPO_PATH / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"


# Open the database and check what we need is there
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
if "reports" not in tables:
    raise SystemExit("reports not found - run pipeline/section4_reports.py first.")

REQUIRED_COLUMNS = ["Safetyreport ID", "Reactions", "SOC"]
csv_columns = con.sql(f"""
    SELECT * FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true) LIMIT 0
""").columns
missing = [col for col in REQUIRED_COLUMNS if col not in csv_columns]
if missing:
    raise SystemExit(f"The CSV is missing required columns: {missing}")


# Split the packed Reactions / SOC cells into one row per reaction
# "Nausea / Headache" -> two rows. The SOC column is a matching list in the same order,
# so the two unnest() calls pair the 1st reaction with the 1st SOC, and so on
# (checked in exploration/section5_check_events.py: the lists always have the same length).
# Only reports in our reports table.
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE reaction_items AS
    SELECT "Safetyreport ID"                          AS report_id,
           unnest(string_split(Reactions, ' / '))     AS pt_raw,
           unnest(string_split(SOC, ' / '))           AS soc_raw
    FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
    WHERE Reactions IS NOT NULL
      AND "Safetyreport ID" IN (SELECT report_id FROM reports)
""")


# Cleanup the reaction terms and SOCs, so we can group them later.
# pt:  uppercase, squash repeated spaces, trim the ends ("Nausea " -> "NAUSEA").
#      Same idea as normalized_name for drugs in section 3, but punctuation is kept,
#      because it's part of real PT names (e.g. "NIKOLSKY'S SIGN POSITIVE").
# soc: "NA" means the data provider had no SOC for that PT, so it becomes unknown.
con.execute("""
    CREATE OR REPLACE TEMP TABLE reaction_items_clean AS
    SELECT report_id,
           pt_raw,
           trim(regexp_replace(upper(pt_raw), ' +', ' ', 'g'))      AS pt,
           CASE WHEN trim(soc_raw) = 'NA' THEN NULL ELSE trim(soc_raw) END AS soc
    FROM reaction_items
""")

# Build report_events table.
# One row per (report, PT). GROUP BY does two things:
# - combines all of a report's rows, so if its rows list different reactions
#   (1,605 reports), the report keeps every reaction from any row
# - counts a reaction once per report even if it's on several rows
#   (PDF section 6: a report shouldn't count more than once for the same pair)
# Each PT always has the same SOC, so any_value(soc) just picks that SOC.
con.execute("""
    CREATE OR REPLACE TABLE report_events AS
    SELECT report_id,
           pt,
           any_value(soc) AS soc
    FROM reaction_items_clean
    GROUP BY report_id, pt
    ORDER BY report_id, pt
""")

# Build event_dictionary table.
# One row per reaction term as written, with its cleaned PT and SOC, so we can always
# trace a PT back to how it was reported (PDF 5.1). n_reports = reports using that spelling.
con.execute("""
    CREATE OR REPLACE TABLE event_dictionary AS
    SELECT pt_raw,
           pt,
           any_value(soc)              AS soc,
           count(DISTINCT report_id)   AS n_reports
    FROM reaction_items_clean
    GROUP BY pt_raw, pt
    ORDER BY pt, n_reports DESC
""")



# Print a summary so we can check the results
print("report_events:")
con.sql("""
    SELECT count(*)                          AS rows_in_table,
           count(DISTINCT (report_id, pt))   AS unique_report_pt_pairs,
           count(DISTINCT report_id)         AS reports_with_reactions,
           (SELECT count(*) FROM reports)    AS reports_in_reports_table,
           count(DISTINCT pt)                AS distinct_pts,
           count(*) FILTER (WHERE soc IS NULL) AS rows_soc_unknown
    FROM report_events
""").show()

print("event_dictionary:")
con.sql("""
    SELECT count(*)            AS spellings_as_written,
           count(DISTINCT pt)  AS cleaned_pts
    FROM event_dictionary
""").show()

print("Reports per SOC:")
con.sql("""
    SELECT coalesce(soc, 'unknown') AS soc, count(DISTINCT report_id) AS reports
    FROM report_events
    GROUP BY 1
    ORDER BY 2 DESC
""").show(max_rows=30, max_width=200)

print("Most common PTs:")
con.sql("""
    SELECT pt, soc, count(*) AS reports
    FROM report_events
    GROUP BY pt, soc
    ORDER BY reports DESC
    LIMIT 10
""").show(max_width=200)

con.close()
print(f"Saved report_events and event_dictionary to {DATABASE_PATH}")

"""
PDF Section 5 - Adverse-Event Standardization (checks)

The PDF wants reactions at the MedDRA Preferred Term (PT) level, with the System Organ
Class (SOC) kept for grouping, and the original reported term stored.

Our Reactions column holds every PT of a report in one cell, separated by " / ", and
the SOC column is a matching list in the same order (1st SOC belongs to 1st PT).
This script checks the things we need to know before building report_events.
It only prints results, it doesn't change anything.

Only looks at reports we use (the ones in the reports table), so run
pipeline/section4_reports.py first.

Findings (October 2026, our 1,755,193 reports):
- Reactions and SOC have the same number of items on every row, so pairing them by
  position is safe. 1,648 rows have no reactions.
- 25,399 PT spellings become 16,769 PTs after uppercasing and tidying spaces
  (e.g. "Nausea" and "NAUSEA" are the same PT).
- Every PT always has the same SOC (0 PTs with 2+ SOCs), so there's no conflict to solve.
- 2,938 reaction mentions (83 PTs) have SOC "NA". Many are recent MedDRA terms
  (e.g. "Metabolic dysfunction-associated steatohepatitis", "Arrhythmia induced
  cardiomyopathy"), so the provider's SOC lookup seems to use an older MedDRA version
  than some of the reports.
- 1,605 reports have rows that list different reactions, so combining all rows adds
  reactions for them.
- Only 4 of our reports have no reactions on any row.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
CSV_PATH = REPO_PATH / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"

# read_only = we can look at the tables but can't change them.
con = duckdb.connect(str(DATABASE_PATH), read_only=True)


# Reactions and SOC text for every row of our reports
# row_number() gives each CSV row its own number, so we can tell a report's rows apart.
con.execute(f"""
    CREATE TEMP TABLE reaction_rows AS
    SELECT row_number() OVER ()   AS row_num,
           "Safetyreport ID"      AS report_id,
           Reactions              AS reactions,
           SOC                    AS socs
    FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
    WHERE "Safetyreport ID" IN (SELECT report_id FROM reports)
""")


# Split the cells into one row per reaction
# string_split turns "Nausea / Headache" into the list ['Nausea', 'Headache'].
# Two unnest() calls in the same SELECT are lined up item by item, so the 1st PT is
# paired with the 1st SOC, the 2nd with the 2nd, and so on.
con.execute("""
    CREATE TEMP TABLE reaction_items AS
    SELECT row_num, report_id,
           unnest(string_split(reactions, ' / ')) AS pt_raw,
           unnest(string_split(socs, ' / '))      AS soc_raw
    FROM reaction_rows
    WHERE reactions IS NOT NULL
""")

print("Do Reactions and SOC always have the same number of items?")
con.sql("""
    SELECT count(*) FILTER (WHERE len(string_split(reactions, ' / ')) = len(string_split(socs, ' / ')))  AS rows_same,
           count(*) FILTER (WHERE len(string_split(reactions, ' / ')) <> len(string_split(socs, ' / '))) AS rows_different,
           count(*) FILTER (WHERE reactions IS NULL)                                                    AS rows_no_reactions
    FROM reaction_rows
""").show()


# How many PTs once capitals and spaces are tidied?
print("PTs as written vs after uppercasing and tidying spaces:")
con.sql("""
    SELECT count(DISTINCT pt_raw)                                          AS pts_as_written,
           count(DISTINCT trim(regexp_replace(upper(pt_raw), ' +', ' ', 'g'))) AS pts_cleaned,
           count(*) FILTER (WHERE trim(pt_raw) = '')                       AS empty_items
    FROM reaction_items
""").show()


# Checking does each PT always get the same SOC?
# In MedDRA a PT can belong to more than one SOC, so the data might not be consistent.
con.execute("""
    CREATE TEMP TABLE pt_socs AS
    SELECT upper(trim(pt_raw)) AS pt, soc_raw AS soc, count(DISTINCT report_id) AS reports
    FROM reaction_items
    GROUP BY 1, 2
""")
print("PTs that appear with more than one SOC:")
con.sql("""
    SELECT count(*) AS pts_with_2plus_socs,
           (SELECT count(DISTINCT pt) FROM pt_socs) AS all_pts
    FROM (SELECT pt FROM pt_socs GROUP BY pt HAVING count(DISTINCT soc) > 1)
""").show()
print("Examples (biggest first):")
con.sql("""
    SELECT pt, string_agg(soc || ' (' || reports || ')', ' | ' ORDER BY reports DESC) AS socs_and_reports
    FROM pt_socs
    WHERE pt IN (SELECT pt FROM pt_socs GROUP BY pt HAVING count(DISTINCT soc) > 1)
    GROUP BY pt
    ORDER BY sum(reports) DESC
    LIMIT 10
""").show(max_width=250)


# Reactions with SOC "NA"
print("Reaction mentions with SOC = 'NA':")
con.sql("""
    SELECT count(*) AS mentions, count(DISTINCT upper(trim(pt_raw))) AS distinct_pts
    FROM reaction_items WHERE soc_raw = 'NA'
""").show()
con.sql("""
    SELECT upper(trim(pt_raw)) AS pt, count(*) AS mentions
    FROM reaction_items WHERE soc_raw = 'NA'
    GROUP BY 1 ORDER BY 2 DESC LIMIT 10
""").show()


# Checking reports whose rows list different reactions
# For each report: how many different PTs it has across ALL its rows, vs the most
# any single row has. If the first is bigger, some rows list reactions others don't.
print("Reports whose rows don't all list the same reactions:")
con.sql("""
    WITH per_row AS (
        SELECT report_id, row_num, count(DISTINCT upper(trim(pt_raw))) AS pts_in_row
        FROM reaction_items GROUP BY report_id, row_num
    ),
    per_report AS (
        SELECT report_id, count(DISTINCT upper(trim(pt_raw))) AS pts_all_rows
        FROM reaction_items GROUP BY report_id
    )
    SELECT count(*) AS reports_where_combining_rows_adds_reactions
    FROM per_report
    JOIN (SELECT report_id, max(pts_in_row) AS most_in_one_row FROM per_row GROUP BY report_id) USING (report_id)
    WHERE pts_all_rows > most_in_one_row
""").show()


# Reports with no reactions at all
print("Our reports with no reactions on any row:")
con.sql("""
    SELECT count(*) AS reports_without_reactions,
           (SELECT count(*) FROM reports) AS all_our_reports
    FROM reports
    WHERE report_id NOT IN (SELECT DISTINCT report_id FROM reaction_items)
""").show()

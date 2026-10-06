"""
PDF Section 7 - Comparator Framework

Builds one table and saves it in data/faers.duckdb:
    comparator_sets:  for every target drug and each of the three comparators, the drugs
                      that make up its comparison group (reference set D in PDF section 8)

The three comparators:
    curated_universe  C1: all other medications in our data. Our data only has our 55
                      drugs, so this is the "curated-universe comparator", NOT all of FAERS.
    same_class        C2: the other drugs in the same therapeutic class (study_class).
    pairwise          C3: one second drug. The PDF says "selected by the analyst"; we use
                      each drug's pairwise_comparator from reference/medications.csv.

Rules we chose:
- Drugs alone in their class have no same_class comparator.
- Reports that also have the target drug as a suspect are left out of every comparison
  group, so a report is never on both sides of the 2x2 table. That rule is applied when
  counting in section 8, the summary at the end shows its effect.

Requires pipeline/section3_drugs.py to have been run first (uses report_drugs).
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
MEDICATIONS_PATH = REPO_PATH / "reference" / "medications.csv"
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"


# Open the database and load drugs
con = duckdb.connect(str(DATABASE_PATH))

tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
if "report_drugs" not in tables:
    raise SystemExit("report_drugs not found - run pipeline/section3_drugs.py first.")


# Each drug's class and default pairwise comparator, from the project's medication list.
# is_weak: medications.csv marks cross-class comparators that only share a patient group as "WEAK" (e.g. paroxetine vs lorazepam).
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE medications AS
    SELECT medication                       AS drug,
           study_class                      AS drug_class,
           pairwise_comparator,
           rationale                        AS pairwise_rationale,
           contains(rationale, 'WEAK')      AS is_weak
    FROM read_csv('{MEDICATIONS_PATH.as_posix()}')
    WHERE medication IN (SELECT DISTINCT canonical_drug FROM report_drugs)
""")

# Every pairwise comparator must be one of our drugs and not the drug itself.
bad = con.sql("""
    SELECT drug, pairwise_comparator FROM medications
    WHERE pairwise_comparator NOT IN (SELECT drug FROM medications)
       OR pairwise_comparator = drug
""").fetchall()
if bad:
    raise SystemExit(f"These pairwise comparators aren't valid drugs on our list: {bad}")


# Build the three comparison groups for every drug
# One row per (target drug, comparator, drug in its comparison group).
# CROSS JOIN pairs every drug with every drug,
# the WHERE keeps the right ones.
con.execute("""
    CREATE OR REPLACE TABLE comparator_sets AS

    -- C1: every other drug on our list
    SELECT t.drug AS target_drug, 'curated_universe' AS comparator, r.drug AS reference_drug
    FROM medications t CROSS JOIN medications r
    WHERE r.drug <> t.drug

    UNION ALL

    -- C2: every other drug in the same class.
    -- A drug alone in its class gets no rows here, so it has no same_class comparator.
    SELECT t.drug, 'same_class', r.drug
    FROM medications t CROSS JOIN medications r
    WHERE r.drug <> t.drug AND r.drug_class = t.drug_class

    UNION ALL

    -- C3: the one pairwise comparator from medications.csv
    SELECT drug, 'pairwise', pairwise_comparator
    FROM medications

    ORDER BY target_drug, comparator, reference_drug
""")



# Print a summary
print("comparator_sets: rows per comparator")
con.sql("""
    SELECT comparator, count(DISTINCT target_drug) AS target_drugs, count(*) AS rows_in_table
    FROM comparator_sets
    GROUP BY comparator ORDER BY comparator
""").show()

print("Drugs with no same_class comparator (alone in their class):")
con.sql("""
    SELECT drug, drug_class FROM medications
    WHERE drug NOT IN (SELECT target_drug FROM comparator_sets WHERE comparator = 'same_class')
    ORDER BY drug
""").show(max_width=200)

print("Pairwise comparators (from medications.csv):")
con.sql("""
    SELECT m.drug, m.pairwise_comparator,
           m.drug_class = c.drug_class AS same_class,
           m.is_weak,
           m.pairwise_rationale
    FROM medications m JOIN medications c ON c.drug = m.pairwise_comparator
    ORDER BY m.is_weak DESC, same_class, m.drug
""").show(max_rows=60, max_width=250)

# Size of each comparison group in reports, before and after leaving out reports that
# C1 is every report of the other drugs, so it's simply: all reports minus the target's.
print("Comparison group sizes for a few drugs (in reports):")
con.sql("""
    WITH target_reports AS (
        SELECT canonical_drug AS target_drug, report_id FROM report_drugs
    ),
    group_reports AS (
        SELECT cs.target_drug, cs.comparator, rd.report_id
        FROM comparator_sets cs
        JOIN report_drugs rd ON rd.canonical_drug = cs.reference_drug
        WHERE cs.comparator <> 'curated_universe'
    )
    SELECT g.target_drug, g.comparator,
           count(DISTINCT g.report_id)                                       AS reports_before,
           count(DISTINCT g.report_id) FILTER (WHERE t.report_id IS NULL)    AS reports_after,
           count(DISTINCT g.report_id) FILTER (WHERE t.report_id IS NOT NULL) AS left_out_shared_reports
    FROM group_reports g
    LEFT JOIN target_reports t ON t.target_drug = g.target_drug AND t.report_id = g.report_id
    WHERE g.target_drug IN ('rivaroxaban', 'atorvastatin', 'omeprazole', 'amoxicillin')
    GROUP BY g.target_drug, g.comparator
    ORDER BY g.target_drug, g.comparator
""").show(max_width=200)

con.sql("""
    SELECT d.canonical_drug AS target_drug, 'curated_universe' AS comparator,
           (SELECT count(DISTINCT report_id) FROM report_drugs) - count(DISTINCT d.report_id)
               AS reports_after
    FROM report_drugs d
    WHERE d.canonical_drug IN ('rivaroxaban', 'atorvastatin', 'omeprazole', 'amoxicillin')
    GROUP BY d.canonical_drug
    ORDER BY target_drug
""").show(max_width=200)

con.close()
print(f"Saved comparator_sets to {DATABASE_PATH}")

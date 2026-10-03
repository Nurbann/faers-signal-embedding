"""
PDF Section 3 - Building the drug name corrections list

The data provider already matched every drug name in the reports to a standard drug
(the "Generic Name (Cleaned)" column). This script finds names that were matched to
the wrong drug and writes them to reference/drug_name_corrections.csv, which
pipeline/section3_drugs.py then applies.

PDF section 3 says names should only be merged into one drug "when scientifically
appropriate," combination products must stay separate, and we
should apply a curated dictionary. This file is how that dictionary is built.

Each rule below finds names for one problem. Every name it finds becomes a row:
    fix = remove     the name is not really that drug, so its rows are dropped
    fix = reassign   the name belongs to another drug on our list, so it's moved there

DISCLAIMER:
The wrong-drug and reassign names were found by running the orignal data
through CLAUDE code.

Run this only when the rules change, then check the output and commit the CSV.
The pipeline does not run it.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent.parent
CSV_PATH = REPO_PATH / "raw_data" / "FAERS_4_SSA_2004-2025_drug_rows.csv"
OUTPUT_PATH = REPO_PATH / "reference" / "drug_name_corrections.csv"

con = duckdb.connect()


# Make a table (names) with one row for each pair of (standard drug, raw name).
# name_upper is the name in capitals, so the rules don't have to worry about case.
# n_suspect = how many reports have that name as a suspect drug (for checking only).
con.execute(f"""
    CREATE TABLE names AS
    SELECT "Generic Name (Cleaned)" AS canonical_drug,
           Medicinalproduct         AS raw_drug_name,
           upper(Medicinalproduct)  AS name_upper,
           count(DISTINCT "Safetyreport ID")
               FILTER (WHERE "Drug Characterization" = '1') AS n_suspect
    FROM read_csv('{CSV_PATH.as_posix()}', all_varchar = true)
    GROUP BY 1, 2
""")


# Small helpers so the rules below read like plain English.
# They return a piece of SQL that checks name_upper.
def contains(text):
    return f"contains(name_upper, '{text}')"

def matches(pattern):
    return f"regexp_matches(name_upper, '{pattern}')"

def is_exactly(text):
    return f"name_upper = '{text}'"


# Every rule gets added to this list.
RULES = []

def add_rule(category, drug, condition, fix, reason, correct_drug=None):
    RULES.append(dict(category=category, drug=drug, condition=condition,
                      fix=fix, reason=reason, correct_drug=correct_drug))


# DISCLAIMER: CLAUDE Code generated list of wrong-drug matches. Each one is a name that was matched to the wrong drug.
# Each of these is a different medicine that got matched to one of our drugs,
# usually because the names look alike.
WRONG_DRUGS = [
    # (drug it was matched to,   how to find the name,               why it's wrong)
    ("amlodipine",      contains("CALBLOCK"),       "Calblock is azelnidipine, a different drug"),
    ("amoxicillin",     contains("TIMOX"),          "Timox is oxcarbazepine, a different drug"),
    ("cephalexin",      contains("REFLEX"),         "Reflex is mirtazapine (Japan), a different drug"),
    ("cephalexin",      contains("CEFAMEZIN"),      "Cefamezin is cefazolin, a different drug"),
    ("cephalexin",      contains("TOLEXINE"),       "Tolexine is doxycycline, a different drug"),
    ("ciprofloxacin",   is_exactly("LSD"),          "LSD is not ciprofloxacin"),
    ("diazepam",        contains("DYNASTAT"),       "Dynastat is parecoxib, a different drug"),
    ("diazepam",        contains("GIDAZEPAM"),      "Gidazepam is a different benzodiazepine"),
    ("diltiazem",       contains("DETRUSITOL"),     "Detrusitol is tolterodine, a different drug"),
    ("diltiazem",       contains("CARTIA") + " AND " + contains("ASPIRIN"),
                                                    "Cartia (aspirin) is aspirin, not Cartia XT"),
    ("levofloxacin",    contains("LEVAXIN"),        "Levaxin is levothyroxine, a different drug"),
    # "^" = the name starts with OFLOXACIN, so French "LEVOFLOXACINE" is not caught.
    ("levofloxacin",    matches("^OFLOXACIN"),      "Ofloxacin is a different drug from levofloxacin"),
    ("methenamine",     contains("TETRAMIDE"),      "Tetramide is mianserin (Japan), a different drug"),
    ("metformin",       contains("FORTASEC"),       "Fortasec is loperamide, a different drug"),
    ("nitrofurantoin",  contains("AEROBID"),        "Aerobid is flunisolide, a different drug"),
    ("nitrofurantoin",  contains("CLARITHROMYCIN"), "Name mentions clarithromycin, unclear which drug was meant"),
    ("pantoprazole",    contains("(OMEPRAZOLE)"),   "Name mentions omeprazole, unclear which drug was meant"),
    ("penicillin G",    contains("APO-GO"),         "APO-go is apomorphine, a different drug"),
    ("penicillin G",    contains("DICILLIN"),       "Dicillin is most likely dicloxacillin, a different drug"),
    ("sulfamethoxazole / trimethoprim", contains("ITRIZOLE"),
                                                    "Itrizole is itraconazole (Japan), a different drug"),
]
for drug, condition, reason in WRONG_DRUGS:
    add_rule("wrong drug", drug, condition, "remove", reason)


# Move names that were matched to one of our drugs, but are really another drug on our list.
add_rule("other drug on our list", "simvastatin", matches("SELOKE+N"),
         "reassign", "Seloken ZOC is metoprolol", correct_drug="metoprolol")
add_rule("other drug on our list", "metoprolol", matches("^SOPROL"),
         "reassign", "Soprol is bisoprolol", correct_drug="bisoprolol")
add_rule("other drug on our list", "penicillin G", contains("VICCILLIN"),
         "reassign", "Viccillin is ampicillin", correct_drug="ampicillin")
add_rule("other drug on our list", "omeprazole", matches("ESOMEPRAZ|NEXIUM"),
         "reassign", "Name says esomeprazole", correct_drug="esomeprazole")
add_rule("other drug on our list", "penicillin V", matches("BENZYL|PENICILLIN G|PENAMECILLIN|PENICILLIN J"),
         "reassign", "Name says benzylpenicillin / penicillin G", correct_drug="penicillin G")

# Amoxicillin names that are really amoxicillin + clavulanate, which is its own drug on
# our list. Brand names like Amoxin Comp, Amoxidura Plus and Spektramox are this combination.
# The (^|[^A-Z])...([^A-Z]|$) part means PLUS / COMP as a separate word, not inside another word.
AMOX_CLAV = "CLAV|CALVUL|CO-AMOXI|SPEKTRAMOX|(^|[^A-Z])(PLUS|COMP)([^A-Z]|$)"
add_rule("other drug on our list", "amoxicillin", matches(AMOX_CLAV) + " AND NOT " + contains("FLUCLOX"),
         "reassign", "Name says amoxicillin + clavulanate, which is its own drug on our list",
         correct_drug="clavulanate / amoxicillin")

# Related antibiotics, but different drugs. Floxapen, Flucil and Flubiclox are flucloxacillin brands.
add_rule("flucloxacillin", "cloxacillin", matches("FLUCLOX|FLOXAPEN|FLUCIL|FLUBICLOX"),
         "remove", "Flucloxacillin is a different drug from cloxacillin")


# Names that clearly mean penicillin V (phenoxymethylpenicillin) and its brands.
CLEARLY_PEN_V = ("PENICILLIN[- ]?V|PHENOXY|PEN[- ]?VK|VEETIDS|PENHEXAL|OSPEN|ISOCILLIN|"
                 "MEGACILLIN|APOCILLIN|CALCIPEN|KAVEPENIN|AVOCILLIN")
PEN_G = "BENZYL|PENICILLIN G|PENAMECILLIN|PENICILLIN J"        # already moved in chunk 3
LOOKS_LIKE_PENICILLIN = "PEN|PCN|CILLIN"

# Says "penicillin" but not which one, e.g. just "PENICILLIN" or "PENICILLIN NOS".
add_rule("not clearly penicillin V", "penicillin V",
         "NOT " + matches(CLEARLY_PEN_V + "|" + PEN_G) + " AND " + matches(LOOKS_LIKE_PENICILLIN),
         "remove", "Only says penicillin, can't tell which kind")
# Not a penicillin at all, e.g. "SODIUM CHLORIDE 0.9% W/V" or "RINDERON V" (a steroid cream).
add_rule("not clearly penicillin V", "penicillin V",
         "NOT " + matches(LOOKS_LIKE_PENICILLIN + "|" + CLEARLY_PEN_V),
         "remove", "Not a penicillin at all")


# PDF section 3 says keep combination products separate. A name is treated as a
# combination if it mentions a second ingredient or a known combination brand.
SECOND_INGREDIENT = (
    # hydrochlorothiazide / HCTZ in its many spellings ([^L] skips the DILTHIAZEM misspelling)
    "HCT|(^|[^L])THIAZ|THYAZ|TIAZID|HYDROCHLOROT|HYDROCHLOROZDE|"
    # other second ingredients
    "INDAPAMID|OLMESARTAN|IRBESARTAN|VALSARTAN|ASPIRIN|TENELI|GUAIFENESIN|FLUCLOX|"
    # combination brands
    "METAGLIP|EFFICIB|HYTACAND|COKENZEN|UNISIA|LODOZ|SEVIKAR|AXELER|VASCORD|VOCADO|ZOLNOR|"
    "PRAVADUAL|RABECURE|NEXIUM HP|JARDIANCE DUO|LASIX [+] K|OMEPRAZOLE ?[+] ?SODIUM"
)
# Drugs that often appear as the second ingredient in someone else's pill.
OUR_DRUGS_IN_COMBOS = {
    "amlodipine": "AMLODIP", "perindopril": "PERINDOPRIL", "lisinopril": "LISINOPRIL",
    "bisoprolol": "BISOPROL", "metoprolol": "METOPROL", "ramipril": "RAMIPRIL",
    "metformin": "METFORMIN", "telmisartan": "TELMISARTAN", "candesartan": "CANDESARTAN",
    "losartan": "LOSARTAN", "atorvastatin": "ATORVASTATIN", "simvastatin": "SIMVASTATIN",
    "rosuvastatin": "ROSUVASTATIN",
}

# "PLUS" / "COMP" as a separate word usually means a combination (e.g. Micardis Plus, Cozaar Comp),
# EXCEPT: trial labels like "COMP-ENA+" (plain enalapril), and "COMP" meaning tablets in
# Spanish/French ("28 COMP", "20 MG COMP", "COMP RECUBIERTOS").
PLUS_OR_COMP = "(^|[^A-Z])(PLUS|COMP)([^A-Z]|$)"
NOT_A_COMBINATION = "COMP-[A-Z]+[+]|[0-9] ?COMP|MG COMP|COMP RECUB|PLUS METABOLITE|PENICILLIN G COMP"

single_drugs = [row[0] for row in con.sql(
    "SELECT DISTINCT canonical_drug FROM names WHERE canonical_drug NOT LIKE '%/%'").fetchall()]
for drug in single_drugs:
    other_drugs = "|".join(stem for name, stem in OUR_DRUGS_IN_COMBOS.items() if name != drug)
    condition = (f"({matches(SECOND_INGREDIENT + '|' + other_drugs)} "
                 f"OR ({matches(PLUS_OR_COMP)} AND NOT {matches(NOT_A_COMBINATION)}))")
    add_rule("combination product", drug, condition, "remove",
             "Combination pill or several drugs in one name (PDF 3 step 3: keep combinations separate)")



# Apply every rule and save the list
# Each rule becomes one SELECT; UNION ALL stacks their results into one table.
selects = []
for rule in RULES:
    correct = f"'{rule['correct_drug']}'" if rule["correct_drug"] else "NULL"
    reason = rule["reason"].replace("'", "''")          # SQL needs ' written as ''
    selects.append(f"""
        SELECT canonical_drug, raw_drug_name, n_suspect,
               '{rule['fix']}' AS fix, {correct} AS correct_drug,
               '{rule['category']}' AS category, '{reason}' AS reason
        FROM names
        WHERE canonical_drug = '{rule['drug']}' AND ({rule['condition']})""")
con.execute("CREATE TABLE corrections AS " + " UNION ALL ".join(selects))

# The combination rule is the broadest, so if a name was also caught by a more
# specific rule (e.g. SOPROL (BISOPROL FUMARATE) is moved to bisoprolol), the
# specific rule wins.
con.execute("""
    DELETE FROM corrections
    WHERE category = 'combination product'
      AND (canonical_drug, raw_drug_name) IN
          (SELECT canonical_drug, raw_drug_name FROM corrections WHERE category <> 'combination product')
""")

# Any other name caught twice means two rules disagree, so stop.
doubles = con.sql("""
    SELECT canonical_drug, raw_drug_name FROM corrections
    GROUP BY 1, 2 HAVING count(*) > 1
""").fetchall()
if doubles:
    raise SystemExit(f"These names were caught by more than one rule: {doubles}")

con.execute(f"""
    COPY (
        SELECT canonical_drug, raw_drug_name, fix, correct_drug, category, reason
        FROM corrections
        ORDER BY canonical_drug, category, raw_drug_name
    ) TO '{OUTPUT_PATH.as_posix()}' (HEADER)
""")

# Print Summary to Check the Results.
print("Corrections by category:")
con.sql("""
    SELECT category, fix, count(*) AS names, sum(n_suspect) AS suspect_reports
    FROM corrections
    GROUP BY category, fix
    ORDER BY suspect_reports DESC
""").show()

print("Biggest names in the list (worth checking by hand):")
con.sql("""
    SELECT canonical_drug, raw_drug_name, fix, coalesce(correct_drug, '') AS moved_to, n_suspect
    FROM corrections
    ORDER BY n_suspect DESC
    LIMIT 25
""").show(max_width=200)

print(f"Saved {con.sql('SELECT count(*) FROM corrections').fetchone()[0]:,} names to {OUTPUT_PATH}")

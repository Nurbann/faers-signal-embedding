# CMPT 496 Capstone Project: FAERS Signal Embedding Platform

## How to Setup the Project

### 1. Clone the repository

```
git clone <repository-url>
cd cmpt496-faers-signal-embedding
```

### 2. Add the raw data

The raw FAERS data file (~9 GB) which is too large for GitHub, so it is shared on Google Drive instead.

1. Download `FAERS_4_SSA_2004-2025_drug_rows.csv` from Google Drive
2. Drag the downloaded CSV into the `raw_data` folder.

The file name must stay exactly `FAERS_4_SSA_2004-2025_drug_rows.csv` or the scripts won't find it.

When you're done, the project should look like this:

```
cmpt496-faers-signal-embedding/
├── raw_data/
│   └── FAERS_4_SSA_2004-2025_drug_rows.csv   (you add this, from Google Drive)
├── reference/
│   ├── medications.csv                        (included in the repo)
│   └── drug_name_corrections.csv              (included in the repo)
├── exploration/
│   ├── section2_check_data.py
│   ├── section3_build_drug_corrections.py
│   ├── section4_check_duplicates.py
│   └── section5_check_events.py
├── pipeline/
│   ├── section3_drugs.py
│   ├── section4_reports.py
│   ├── section5_events.py
│   ├── section6_pairs.py
│   └── section7_comparators.py
├── data/                                      (created when you run the pipeline)
│   └── faers.duckdb
├── run_pipeline.py                            (runs every pipeline script in order)
├── export_tables.py                           (optional: saves the tables as CSV files)
├── exports/                                   (created by export_tables.py)
├── .gitignore
└── README.md
```

### 3. Install Python packages

Requires Python 3.10 or newer.

```
pip install duckdb
```

## Running

Run scripts from the main project folder.

### Rebuild everything (one command)

```
python run_pipeline.py
```

This runs every pipeline script in the right order and builds all the tables in
data/faers.duckdb. It takes about 25 seconds. If one script fails, it stops and shows the error. 
Use this after cloning, or any time something changes.

If the drug name correction rules in exploration/section3_build_drug_corrections.py
were changed, run that script first to rebuild reference/drug_name_corrections.csv,
then run python run_pipeline.py.


### Looking at the tables (CSV export)

The tables are stored in data/faers.duckdb, which can't be opened in Excel. To get CSV copies, run this after run_pipeline.py:

```
python export_tables.py
```

It writes one CSV per table to the exports/ folder (not on GitHub and is created when the script is ran). 
To export only some tables, name them: python export_tables.py reports eligible_pairs

Excel can only show about 1 million rows. For bigger tables (reports, report_drugs,
report_events) it also writes tablename_preview.csv with the first 1,000 rows, which opens in Excel. 


### Exploration scripts

These only print information to check the data, except section3_build_drug_corrections.py,
which rebuilds reference/drug_name_corrections.csv. They are not part of run_pipeline.py.

```
python exploration/section2_check_data.py
python exploration/section3_build_drug_corrections.py
python exploration/section4_check_duplicates.py
python exploration/section5_check_events.py
```

## Folders

| Folder | Purpose |
|---|---|
| `raw_data/` | The original FAERS CSV (not on GitHub) |
| `reference/` | Small lookup files the pipeline uses |
| `exploration/` | Scripts used to inspect the data and build reference files |
| `pipeline/` | Scripts that build the tables, one per PDF section |
| `data/` | The database the pipeline creates (not on GitHub) |

### About reference/medications.csv

It comes from the starter program we were given and is used by pipeline/section3_drugs.py

### About reference/drug_name_corrections.csv

The data provider matched every drug name in the reports to a standard drug. Some were
matched to the wrong drug (for example ITRIZOLE, an antifungal, was matched to
sulfamethoxazole / trimethoprim), and some combination pills were matched to a single drug.
This file lists 2,121 names to remove or move to the correct drug, with the reason for each.
It is built by exploration/section3_build_drug_corrections.py and used by pipeline/section3_drugs.py.

Disclosure: As of October 10, 2026 the hardcoded list within section3_build_drug_corrections.py of wrong and reassign names were generated with the help of CLAUDE Code OPUS 5.5

### Drug mapping rules

These rules decide how drug names in the reports are mapped to our 55 medications.
They were confirmed in an email with Prof. Abdullah (October 3, 2026).

1. reference/medications.csv and its study_class column are the reference list of
   drugs and drug classes. The file is kept unchanged from the starter program.
2. Different active ingredients are never merged, even within the same class
   (e.g. flucloxacillin is not counted as cloxacillin). Reports for a drug that is
   not one of our 55 medications are not counted.
3. Names that are a different medicine (e.g. ITRIZOLE is itraconazole, not
   sulfamethoxazole / trimethoprim) are removed.
4. Names that belong to another drug on our list are moved to that drug
   (e.g. SELOKEN ZOC is metoprolol, not simvastatin).
5. Combination pills stay separate from single-ingredient drugs (PDF section 3 step 3).
   Combinations on our list are kept and put in the class of their main ingredient
   (e.g. lisinopril / hydrochlorothiazide is in the ACE Inhibitor class).
   Combinations not on our list are removed.
6. Names too vague to tell which drug was meant (e.g. just "PENICILLIN") are removed.

All corrections are listed in reference/drug_name_corrections.csv with the reason for
each, and built by exploration/section3_build_drug_corrections.py.

### About deduplication

The PDF (section 4) asks to keep only the latest version of each FAERS case. Our data
comes from openFDA, which already does this: the Safetyreport ID is the case ID, and
"openFDA only shows the most recent version" of each report
(open.fda.gov/fields/drugevent.yaml). As the PDF says to do when data was already
deduplicated upstream, we record this instead of deduplicating again.
exploration/section4_check_duplicates.py checks that our data agrees. About 0.05% of
reports are identical to another report under a different ID; without a case ID these
can't be told apart from different patients, so they are kept.

### About reaction terms (MedDRA)

Reactions in FAERS are coded with MedDRA, the standard dictionary of medical terms. 
The Reactions column already holds MedDRA Preferred Terms (PTs), and the SOC column holds the System Organ Class (body system) for each one. pipeline/section5_events.py splits them
into one row per reaction and standardizes the PTs by uppercasing and tidying spaces.
We don't have the MedDRA dictionary itself, so old terms are not updated to newer names
and the MedDRA version is "as reported" (not given by openFDA). 83 PTs have no SOC in
the data ("NA") and are stored with SOC unknown. The original spelling of every term is
kept in the event_dictionary table.

### About the comparators

Each Drug x Outcome signal is calculated against three comparison groups, 
listed in the comparator_sets table:

- curated_universe (C1): all other drugs in our data. Our data only has our 55
  medications, so this is a curated-universe comparator, not all of FAERS.
- same_class (C2): the other drugs in the same class (study_class in medications.csv).
  The 6 drugs alone in their class have no same_class comparator.
- pairwise (C3): one second drug, the pairwise_comparator in medications.csv.

Reports that also have the target drug as a suspect are left out of all three
comparison groups, so a report is never on both sides of the comparison.

### About data/

The data folder isn't on GitHub. It gets created when you run the pipeline
scripts, which save their tables to data/faers.duckdb. If it's missing or
out of date, just run the scripts again to rebuild it.
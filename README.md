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
│   ├── section5_check_events.py
│   └── section9_check_temporal.py
├── pipeline/
│   ├── section3_drugs.py
│   ├── section4_reports.py
│   ├── section5_events.py
│   ├── section6_pairs.py
│   ├── section7_comparators.py
│   ├── section8_signals.py
│   ├── section9_temporal.py
│   ├── section10_demographics.py
│   ├── section11_robustness.py
│   ├── section12_class_anomaly.py
│   ├── section13_uncertainty.py
│   └── section14_embedding.py
├── data/                                      (created when you run the pipeline)
│   └── faers.duckdb
├── run_pipeline.py                            (runs every pipeline script in order)
├── export_tables.py                           (optional: saves the tables as CSV files)
├── exports/                                   (created by export_tables.py)
├── export_handoff.py                          (saves the tables the ML / visualization work needs)
├── handoff/                                   (created by export_handoff.py)
├── .gitignore
└── README.md
```

### 3. Install Python packages

Requires Python 3.10 to 3.14 and DuckDB 1.x (not DuckDB 2.0; see below).

pip install "duckdb<2" pandas scikit-learn

The quotes around duckdb<2 are needed, or the terminal reads < as a redirect. This installs DuckDB 1.5.6, the last 1.x version.

duckdb runs all the pipeline scripts. pandas and scikit-learn are used by pipeline/section14_embedding.py (robust scaling) and exploration/section9_check_temporal.py

**Why DuckDB 2.0 doesn't work**

DuckDB 2.0 (October 2026) removed fetchone() from the results of con.sql(...). Our scripts use con.sql(...).fetchone() to read single numbers, such as a count of reports, so with DuckDB 2.0 they stop with:

AttributeError: Relations no longer have fetchone(): a relation keeps no result between calls,
so every call runs it again. Use rel.limit(1).fetchall() instead

python run_pipeline.py gets through sections 3 to 7 and then fails at pipeline/section8_signals.py. The same call is also in export_handoff.py, export_tables.py, exploration/section2_check_data.py and exploration/section3_build_drug_corrections.py. Everything else we use (fetchall(), .df(), con.execute(...).fetchone()) still works in 2.0. Until those lines are changed, install DuckDB 1.x.

To check which version you have:

python -c "import duckdb; print(duckdb.__version__)"

If it prints 2.x, run pip install "duckdb<2" to go back to 1.5.6.

Why you may need an older Python

DuckDB 1.5.6 only has ready-made installers for Python 3.10, 3.11, 3.12, 3.13 and 3.14. On a newer Python (3.15 or later), pip install "duckdb<2" finds no installer for your Python and tries to build DuckDB from source, which fails or takes a very long time, while plain pip install duckdb gives you 2.0. So if python --version shows 3.15 or newer, install Python 3.14 alongside it (from python.org) and run the project in a virtual environment that uses 3.14:

Windows:

py -3.14 -m venv .venv
.venv\Scripts\activate
pip install "duckdb<2" pandas scikit-learn

macOS / Linux:

python3.14 -m venv .venv
source .venv/bin/activate
pip install "duckdb<2" pandas scikit-learn

Run .venv\Scripts\activate (Windows) or source .venv/bin/activate (macOS / Linux) again each time you open a new terminal, before running the scripts. The .venv folder stays on your computer (.gitignore keeps it off GitHub).

If you already ran the pipeline with DuckDB 2.0: DuckDB 1.x can't open a database file that 2.0 created ("The database file was created with a newer version of DuckDB"). Delete the data/ folder and run python run_pipeline.py again after switching to 1.x.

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


### To export all the data needed for visualization and machine learning

```
python export_handoff.py
```

It writes to the handoff/ folder (not on GitHub):

| Table | Used for |
|---|---|
| signal_embeddings | The 8-D embedding: _scaled columns for the ML, _score columns (0-100) for display |
| embedding_scaling | The median and IQR used to scale each dimension |
| embedding_audit | Every pair's raw dimensions and inputs, including pairs not in the embedding |
| signal_features | ROR, CI, PRR per pair and comparator (Drug x Outcome matrix) |
| signal_features_annual | Yearly ROR per comparator (time series) |
| signal_features_strata | ROR per sex / age group (subgroup views) |

Each table is saved as .csv (opens in Excel; a _preview.csv is added if it's too big) 
and .parquet (smaller and faster for Python). 
DATA_DICTIONARY.txt explains every column. 


### Exploration scripts

These only print information to check the data, except section3_build_drug_corrections.py,
which rebuilds reference/drug_name_corrections.csv. They are not part of run_pipeline.py.

```
python exploration/section2_check_data.py
python exploration/section3_build_drug_corrections.py
python exploration/section4_check_duplicates.py
python exploration/section5_check_events.py
python exploration/section9_check_temporal.py
```

### Machine learning

Run this after run_pipeline.py and export_handoff.py (it reads the handoff/ folder):

```
pip install -r ml/requirements.txt
python ml/run_ml.py
```

It runs the ML steps in order and draws the charts. Results go to outputs/ml/, charts to outputs/figures/ and each step's printout to outputs/ml/logs/ (none of these are on GitHub). Every random step uses seed 42, so the same raw CSV and the same package versions give the same numbers.

To check that a rebuild gives the same results:

```
python ml/check_reproducible.py save my_copy
(rebuild: run_pipeline.py, export_handoff.py, ml/run_ml.py)
python ml/check_reproducible.py compare my_copy
```

## Folders

| Folder | Purpose |
|---|---|
| `raw_data/` | The original FAERS CSV (not on GitHub) |
| `reference/` | Small lookup files the pipeline uses |
| `exploration/` | Scripts used to inspect the data and build reference files |
| `pipeline/` | Scripts that build the tables, one per PDF section |
| `data/` | The database the pipeline creates (not on GitHub) |
| `ml/` | The machine learning scripts |
| `outputs/` | ML results and charts made by ml/run_ml.py (not on GitHub) |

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

### About the signal statistics

pipeline/section8_signals.py fills the 2x2 table for every Drug x Outcome
pair under each comparator, and saves the results in the signal_features table:

- a, b, c, d: report counts (drug + outcome, drug + other outcomes, comparison group +
  outcome, comparison group + other outcomes)
- ror, ror_low, ror_high: Reporting Odds Ratio and its 95% confidence interval
- prr: Proportional Reporting Ratio; rf: reporting fraction a / (a + b)
- continuity_applied: 0.5 was added to all four counts because one of them was 0
- is_signal: the lower end of the confidence interval is above 1

These measure disproportionate reporting, not risk. 
For example, some of the highest RORs come from reporting clusters (one country's reporting program, or lawsuits) rather than from the drug itself.

### About the yearly signals and temporal features

pipeline/section9_temporal.py repeats the section 8 statistics for each calendar year
(signal_features_annual) and summarises each pair's years into the PDF's temporal features
(temporal_features):

- persistence: share of eligible years where the signal rule is met (lower CI above 1)
- trend: slope of log(ROR) over the years (positive = getting stronger)
- volatility: standard deviation of log(ROR) across the years (high = jumps around)
- recent_acceleration: slope of the recent years minus slope of the earlier years

An eligible year needs at least 3 reports for the pair, and a pair needs at least 3 eligible
years, otherwise its features are empty (PDF section 9). About 35% of pairs have enough
years. The features are calculated for all three comparators; the embedding uses the
curated_universe ones. The maths is done in SQL, and exploration/section9_check_temporal.py checks it matches the PDF's own temporal_features() code.

### About demographic heterogeneity

pipeline/section10_demographics.py repeats the section 8 statistics within four patient
groups: male, female, under 65 and 65 plus (signal_features_strata). For each pair it then
calculates H, the standard deviation of the groups' log(ROR) (demographic_features). A high H means the signal is reported much more strongly in some groups than others. 
This is about reporting, not risk for that group.

A group is only used if the pair has at least 3 reports in it, and H needs at least 2 usable
groups (about 78% of pairs). Reports with unknown sex or age aren't in those groups.

### About robustness, class anomaly and uncertainty

Three more embedding features, one script each, all from the section 8 results (all years):

- robustness_features (section 11): R = share of the pair's comparators where the lower end of
  the confidence interval is above 1. R = 1 means the signal holds against all comparators.
- class_anomaly_features (section 12): C = how many standard deviations the drug's log(ROR) is
  from its class peers' log(ROR) for the same outcome (curated_universe). Peers are the other
  drugs in the class that also have the outcome as an eligible pair; at least 3 are needed, so
  only about 18% of pairs have C.
- uncertainty_features (section 13): U = standard error of log(ROR) (curated_universe). Small
  for pairs with many reports, large for pairs with few. Also stores the CI width and the PDF's
  0-100 stability display score.

### About the 8-D signal embedding (the final data scripts output)

pipeline/section14_embedding.py puts the eight dimensions together specified in PDF section 14:

| Dimension | Column | Comes from |
|---|---|---|
| S | signal_strength = log(ROR_global) / (1 + SE) | section 8 (curated_universe) |
| R | comparator_robustness | section 11 |
| P | persistence | section 9 (curated_universe) |
| T | trend | section 9 (curated_universe) |
| V | volatility | section 9 (curated_universe) |
| H | demographic_heterogeneity | section 10 (curated_universe) |
| C | class_anomaly | section 12 |
| U | uncertainty | section 13 |

Tables:
- signal_embeddings: the embedding, for the machine learning (PDF sections 15-18). As in the
  PDF's code, only pairs with all 8 dimensions are kept (12,287 pairs, 29 drugs, 5 classes:
  statins, ACE inhibitors, PPIs, penicillins, fluoroquinolones). Each dimension has its raw
  value, a robust-scaled value (<dimension>_scaled, (x - median) / IQR, for the ML) and a 0-100
  display score (<dimension>_score, percentile, section 19).
- embedding_audit: all 121,439 pairs with their 8 raw dimensions, the inputs each was calculated
  from, dimensions_available and is_complete. Use it to check any number.
- embedding_scaling: the median and IQR used to scale each dimension.

Most pairs are missing at least one dimension (persistence / trend / volatility need 3+ years with 3+ reports; class anomaly needs 3+ class peers), so drugs in classes of 1-3 drugs aren't in the embedding. 
To get the file for the ML work: python export_tables.py signal_embeddings

### About the machine learning

The ML scripts are in ml/ and each one can also be run on its own, in this order:

| Script | What it does |
|---|---|
| step1_health_check.py | Checks the embedding: size, missing dimensions, correlations, extreme values, well-known side effects |
| step2_signal_ml.py | Look-alikes (nearest neighbours), odd ones out (Isolation Forest), the 2-D map (UMAP) and groups (HDBSCAN) on the 12,287 pairs. Compares the odd ones out with a plain ROR ranking |
| step3_checks.py | Are there real groups? Is the map trustworthy? Are the results stable? Ablation |
| step4_events_and_drugs.py | Side-effect families and drug groups, using all 55 drugs |
| make_figures.py | Draws the 9 charts from the saved results, with a caption for each in outputs/figures/captions.txt |

common.py holds the shared settings (the 8 dimensions, the ablation models, seed 42).
requirements.txt lists the exact package versions used, because UMAP and scikit-learn can
give slightly different numbers in other versions.

### About data/

The data folder isn't on GitHub. It gets created when you run the pipeline
scripts, which save their tables to data/faers.duckdb. If it's missing or
out of date, just run the scripts again to rebuild it.

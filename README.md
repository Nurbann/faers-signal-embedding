# CMPT 496 Capstone Project: FAERS Signal Embedding Platform

## How to Setup the Project

### 1. Clone the repository

```
git clone <repository-url>
cd Repo_CMPT_496_Capstone_Project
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
│   └── section3_build_drug_corrections.py
├── pipeline/
│   └── section3_drugs.py
├── data/                                      (created when you run the pipeline)
│   └── faers.duckdb
├── .gitignore
└── README.md
```

### 3. Install Python packages

Requires Python 3.10 or newer.

```
pip install duckdb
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

### About data/

The data folder isn't on GitHub. It gets created when you run the pipeline
scripts, which save their tables to data/faers.duckdb. If it's missing or
out of date, just run the scripts again to rebuild it.
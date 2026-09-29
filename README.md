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
│   └── FAERS_4_SSA_2004-2025_drug_rows.csv
├── exploration/
│   └── section2_check_data.py
├── .gitignore
└── README.md
```

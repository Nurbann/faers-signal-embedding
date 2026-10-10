"""
Exports the tables the machine learning, analysis and visualization work needs into the handoff/ folder.

Run it by hand after run_pipeline.py:
    python export_handoff.py

For each table it writes:
    <table>.csv           opens in Excel (or <table>_preview.csv, the first 1,000 rows, if the
                          table is too big for Excel)
    <table>.parquet       the same data in Parquet (PDF section 23), smaller and faster for Python,
                          and keeps number / true-false types
It also writes DATA_DICTIONARY.txt, explaining every file and every column.

The handoff/ folder is not on GitHub. It can always be made again by running this.
"""

from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"
HANDOFF_PATH = REPO_PATH / "handoff"

EXCEL_MAX_ROWS = 1_048_575
PREVIEW_ROWS = 1_000


# Which tables needed, and what each one is for
HANDOFF_TABLES = {
    "signal_embeddings":
        "The 8-D signal embedding (PDF section 14): one row per Drug x Outcome pair that has all 8 "
        "dimensions. ML: use the _scaled columns. Visualization: use the _score columns (0-100), "
        "e.g. for the signal fingerprint (section 20.2).",
    "embedding_scaling":
        "The median and IQR RobustScaler used for each dimension, to reproduce or undo the scaling: "
        "scaled = (raw - median) / iqr.",
    "embedding_audit":
        "Every Drug x Outcome pair (including ones not in the embedding) with its 8 raw dimensions "
        "and the numbers each was calculated from. Use it to check any value or see why a pair is "
        "missing from signal_embeddings.",
    "signal_features":
        "The 2x2 counts, ROR with 95% CI, PRR and reporting fraction for every pair under each of the "
        "three comparators, all years together (PDF section 8). For the Drug x Outcome matrix "
        "(section 20.5).",
    "signal_features_annual":
        "The same statistics as signal_features, for each calendar year where the pair has 3+ "
        "reports (PDF section 9). For the comparator-sensitive time series (section 20.3).",
    "signal_features_strata":
        "The same statistics as signal_features, within one patient group at a time: male, female, "
        "under_65, 65_plus (PDF section 10). For the subgroup selector (section 20.1).",
}


# What every column means, written into DATA_DICTIONARY.txt
DIMENSIONS = {
    "signal_strength": "S: log(ROR against the curated universe) / (1 + its standard error). Strength of the signal, pulled down when uncertain (PDF 14.1)",
    "comparator_robustness": "R: share of comparators (2 or 3) where the lower CI of the ROR is above 1. 1 = signal against every comparator (PDF 11)",
    "persistence": "P: share of eligible years (3+ reports) where the yearly lower CI is above 1 (PDF 9)",
    "trend": "T: slope of log(ROR) per year across eligible years. Positive = getting stronger (PDF 9)",
    "volatility": "V: standard deviation of the yearly log(ROR). High = jumps around (PDF 9)",
    "demographic_heterogeneity": "H: standard deviation of log(ROR) across male / female / under 65 / 65+ groups. High = differs a lot between groups (PDF 10)",
    "class_anomaly": "C: how many standard deviations the drug's log(ROR) is from its class peers' for the same outcome. Far from 0 = unusual for its class (PDF 12)",
    "uncertainty": "U: standard error of log(ROR). High = few reports, imprecise (PDF 13)",
}

COLUMNS = {
    # which pair
    "canonical_drug": "Drug (standard ingredient name)",
    "drug_class": "Therapeutic class of the drug (study_class from medications.csv)",
    "pt": "Outcome: the reaction, as a MedDRA Preferred Term (uppercase)",
    "soc": "MedDRA System Organ Class (body system) of the reaction; empty if unknown",
    "comparator": "Comparison group: curated_universe (all other drugs in our data), same_class (other drugs in the class), pairwise (one chosen drug)",
    "year": "Calendar year the reports were first received by FDA",
    "stratum": "Patient group: male, female, under_65 or 65_plus",
    "n_reports": "Reports with both the drug (as a suspect) and the outcome, all years",
    # 2x2 table and statistics
    "a": "Reports with the drug and the outcome",
    "b": "Reports with the drug but not the outcome",
    "c": "Comparison group reports with the outcome (reports that also have the drug are left out)",
    "d": "Comparison group reports without the outcome",
    "ror": "Reporting Odds Ratio = (a/b) / (c/d). Above 1 = reported more often than in the comparison group (reporting, not risk)",
    "ror_low": "Lower end of the 95% confidence interval of the ROR",
    "ror_high": "Upper end of the 95% confidence interval of the ROR",
    "se_log_ror": "Standard error of log(ROR)",
    "prr": "Proportional Reporting Ratio = [a/(a+b)] / [c/(c+d)]",
    "rf": "Reporting fraction = a / (a+b): share of the drug's reports that mention the outcome",
    "continuity_applied": "True if a count was 0, so 0.5 was added to a, b, c and d before calculating (less reliable)",
    "is_signal": "True if ror_low > 1",
    # audit inputs
    "ror_global": "ROR against the curated universe, all years (used for S)",
    "ror_global_low": "Lower 95% CI of ror_global",
    "ror_global_high": "Upper 95% CI of ror_global",
    "valid_comparators": "How many comparators the pair has a result for (2 if the drug is alone in its class, else 3)",
    "signal_comparators": "How many of those comparators show a signal (is_signal)",
    "signal_curated_universe": "Signal against the curated universe (empty = no such comparator)",
    "signal_same_class": "Signal against the same class (empty = drug alone in its class)",
    "signal_pairwise": "Signal against the pairwise comparator drug",
    "eligible_years": "Years with 3+ reports for the pair (P, T, V need 3+ such years)",
    "recent_acceleration": "Slope of recent years minus slope of earlier years (PDF 9; not one of the 8 dimensions)",
    "ror_male": "ROR among male patients' reports (empty if fewer than 3 reports)",
    "ror_female": "ROR among female patients' reports (empty if fewer than 3 reports)",
    "ror_under_65": "ROR among patients under 65 (empty if fewer than 3 reports)",
    "ror_65_plus": "ROR among patients 65 and over (empty if fewer than 3 reports)",
    "usable_strata": "How many of the 4 patient groups had 3+ reports (H needs 2+)",
    "n_peers": "Other drugs in the class that also have this outcome with 3+ reports (C needs 3+)",
    "peer_mean_log_ror": "Average log(ROR) of those peers",
    "peer_sd_log_ror": "Standard deviation of the peers' log(ROR)",
    "ci_width_log": "Width of the 95% CI on the log scale = 2 x 1.96 x se_log_ror",
    "dimensions_available": "How many of the 8 dimensions the pair has",
    "is_complete": "True if the pair has all 8 dimensions (these are the pairs in signal_embeddings)",
    # embedding_scaling
    "dimension": "Which of the 8 dimensions",
    "median": "Median RobustScaler subtracted",
    "iqr": "Interquartile range (middle 50%) RobustScaler divided by",
    "pairs": "Pairs used to calculate the median and IQR",
    "raw_min": "Smallest raw value of the dimension",
    "raw_max": "Largest raw value of the dimension",
}
for name, meaning in DIMENSIONS.items():
    COLUMNS[name] = meaning
    COLUMNS[name + "_scaled"] = f"{name}, robust-scaled: (raw - median) / IQR. Use this for the ML"
    COLUMNS[name + "_score"] = f"{name}, 0-100 percentile among the embedding's pairs. For display only"


# Export each table as CSV and Parquet
if not DATABASE_PATH.exists():
    raise SystemExit("data/faers.duckdb not found - run python run_pipeline.py first.")

con = duckdb.connect(str(DATABASE_PATH), read_only=True)
missing = [t for t in HANDOFF_TABLES if t not in [r[0] for r in con.sql("SHOW TABLES").fetchall()]]
if missing:
    raise SystemExit(f"These tables don't exist yet: {missing} - run python run_pipeline.py first.")

HANDOFF_PATH.mkdir(exist_ok=True)
dictionary = ["DATA DICTIONARY - FAERS signal embedding hand-off",
              "Made by export_handoff.py from data/faers.duckdb.",
              "Each table is saved as .csv (Excel) and .parquet (Python). Empty = not available.", ""]

for table, purpose in HANDOFF_TABLES.items():
    rows = con.sql(f"SELECT count(*) FROM {table}").fetchone()[0]
    print(f"Exporting {table} ({rows:,} rows)...", flush=True)

    con.execute(f"COPY {table} TO '{(HANDOFF_PATH / f'{table}.parquet').as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY {table} TO '{(HANDOFF_PATH / f'{table}.csv').as_posix()}' (HEADER)")
    files = f"{table}.csv, {table}.parquet"
    if rows > EXCEL_MAX_ROWS:
        con.execute(f"COPY (SELECT * FROM {table} LIMIT {PREVIEW_ROWS}) "
                    f"TO '{(HANDOFF_PATH / f'{table}_preview.csv').as_posix()}' (HEADER)")
        files += f", {table}_preview.csv (first {PREVIEW_ROWS:,} rows; the full CSV is too big for Excel)"

    # One block per table in the data dictionary.
    dictionary += ["=" * 90, f"{table}   ({rows:,} rows)", f"Files: {files}", purpose, "", "Columns:"]
    for column in con.sql(f"SELECT * FROM {table} LIMIT 0").columns:
        meaning = COLUMNS.get(column)
        if meaning is None:
            print(f"  WARNING: no description for column '{column}' - add it to COLUMNS")
            meaning = "(no description yet)"
        dictionary.append(f"  {column:<34} {meaning}")
    dictionary.append("")

con.close()
(HANDOFF_PATH / "DATA_DICTIONARY.txt").write_text("\n".join(dictionary), encoding="utf-8")


# Summary printing
print(f"\nDone. Files are in {HANDOFF_PATH}\n")
for path in sorted(HANDOFF_PATH.iterdir()):
    print(f"  {path.name:<40} {path.stat().st_size / 1_000_000:>8.1f} MB")

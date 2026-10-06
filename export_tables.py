"""
Exports the tables in data/faers.duckdb to CSV files in the exports/ folder, so they can
be opened in Excel to see what each table made throughout the process.

Run it by hand after run_pipeline.py:
    python export_tables.py                             export every table
    python export_tables.py reports eligible_pairs      export only the tables named

Excel can only show about 1 million rows. For tables bigger than that, a small preview file
(ex: tablename_preview.csv, with the first 1,000 rows) is written as well as the full CSV.

The exports/ folder is not on GitHub and is created when this script is run.

I made this script to help me visualize the created tables better, it is not required but
I believe it will be useful for anyone who wants to see the tables visually, or if we ever
need to check individual tables to find an error along the pipeline.
"""

import sys
from pathlib import Path
import duckdb

REPO_PATH = Path(__file__).parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"
EXPORT_PATH = REPO_PATH / "exports"

EXCEL_MAX_ROWS = 1_048_575                              # Excel's row limit, minus the header row
PREVIEW_ROWS = 1_000

if not DATABASE_PATH.exists():
    raise SystemExit("data/faers.duckdb not found - run python run_pipeline.py first.")

# read_only means can't change anything in the database by accident.
con = duckdb.connect(str(DATABASE_PATH), read_only=True)
EXPORT_PATH.mkdir(exist_ok=True)

# Selecting which tables
# the ones named after "python export_tables.py", or all of them.
all_tables = [row[0] for row in con.sql("SHOW TABLES").fetchall()]
requested = sys.argv[1:]
unknown = [name for name in requested if name not in all_tables]
if unknown:
    raise SystemExit(f"No table called {unknown}. Tables in the database: {all_tables}")
tables = requested if requested else all_tables

summary = []
for table in tables:
    rows = con.sql(f"SELECT count(*) FROM {table}").fetchone()[0]
    csv_file = EXPORT_PATH / f"{table}.csv"
    print(f"Exporting {table} ({rows:,} rows)...", flush=True)

    # COPY, TO, writes the whole table to a CSV file, with column names on the first line.
    con.execute(f"COPY {table} TO '{csv_file.as_posix()}' (HEADER)")

    note = ""
    if rows > EXCEL_MAX_ROWS:
        preview_file = EXPORT_PATH / f"{table}_preview.csv"
        con.execute(f"COPY (SELECT * FROM {table} LIMIT {PREVIEW_ROWS}) "
                    f"TO '{preview_file.as_posix()}' (HEADER)")
        note = f"too big for Excel, open {preview_file.name} instead"

    size_mb = csv_file.stat().st_size / 1_000_000
    summary.append((table, rows, csv_file.name, size_mb, note))

con.close()

print(f"\nDone. Files are in {EXPORT_PATH}\n")
print(f"{'table':<20} {'rows':>12} {'size':>10}   note")
for table, rows, file_name, size_mb, note in summary:
    print(f"{table:<20} {rows:>12,} {size_mb:>8.1f} MB   {note}")

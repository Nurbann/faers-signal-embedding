"""
Runs the whole pipeline in order, so every table in data/faers.duckdb can be rebuilt
with one command instead of running each file by hand.

To run type this in console within the project directory:python run_pipeline.py


The exploration scripts that only print checks (section2_check_data.py and
section4_check_duplicates.py) are not run, because they don't build anything.
"""

import subprocess
import sys
import time
from pathlib import Path

REPO_PATH = Path(__file__).parent

# The pipeline scripts, in the order they have to run (each one uses tables made by the ones before it). 
# When a new section is added, add its script to the end of this list.
PIPELINE_SCRIPTS = [
    "pipeline/section3_drugs.py",
    "pipeline/section4_reports.py",
    "pipeline/section5_events.py",
    "pipeline/section6_pairs.py",
    "pipeline/section7_comparators.py",
    "pipeline/section8_signals.py",
    "pipeline/section9_temporal.py",
    "pipeline/section10_demographics.py",
    "pipeline/section11_robustness.py",
    "pipeline/section12_class_anomaly.py",
    "pipeline/section13_uncertainty.py",
    "pipeline/section14_embedding.py",
]


def run(script):
    """Run one script as if typed in the terminal. Stop everything if it fails."""
    print(f"\n========== Running {script} ==========", flush=True)
    start = time.time()
    # sys.executable = the same Python that's running this file
    result = subprocess.run([sys.executable, str(REPO_PATH / script)])
    if result.returncode != 0:                      # 0 means the script finished without errors
        raise SystemExit(f"\n{script} failed, so the pipeline stopped. Fix the error above and run again.")
    print(f"========== {script} finished in {time.time() - start:.0f} s ==========", flush=True)


total_start = time.time()
for script in PIPELINE_SCRIPTS:
    run(script)
print(f"\nAll done in {time.time() - total_start:.0f} s. Tables are in data/faers.duckdb")

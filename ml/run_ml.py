"""
Runs every ML step in order, so all of outputs/ml/ can be rebuilt with one command.

Run from the main project folder, after python run_pipeline.py and python export_handoff.py:
    python ml/run_ml.py

Stops if a step fails.
Each step's printed results are also saved to outputs/ml/logs/<step>.txt.
The last step (make_figures.py) draws the charts into outputs/figures/.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_PATH = Path(__file__).parent.parent
LOG_PATH = REPO_PATH / "outputs" / "ml" / "logs"

STEPS = [
    "ml/step1_health_check.py",
    "ml/step2_signal_ml.py",
    "ml/step3_checks.py",
    "ml/step4_events_and_drugs.py",
    "ml/make_figures.py",
]

if not (REPO_PATH / "handoff" / "signal_embeddings.parquet").exists():
    raise SystemExit("handoff/ not found - run python run_pipeline.py and python export_handoff.py first.")

# UTF-8 output: without it, Windows can't print the box-drawing characters to a file.
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
LOG_PATH.mkdir(parents=True, exist_ok=True)

total_start = time.time()
for step in STEPS:
    print(f"\n========== Running {step} ==========", flush=True)
    start = time.time()
    log_file = LOG_PATH / (Path(step).stem + ".txt")
    with open(log_file, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(REPO_PATH / step)], cwd=REPO_PATH, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:                    # show it on screen and save it
            print(line, end="", flush=True)
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"\n{step} failed, so the ML run stopped. Fix the error above and run again.")
    print(f"========== {step} finished in {time.time() - start:.0f} s ==========", flush=True)

print(f"\nAll done in {time.time() - total_start:.0f} s. Results are in outputs/ml/, charts in outputs/figures/")

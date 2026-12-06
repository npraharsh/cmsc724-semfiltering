"""Run the whole pipeline in order.

    python experiments/run_all.py            # full run (many hours on CPU)
    python experiments/run_all.py --quick    # small subset, roughly 1-2 hours on CPU

Steps:
    1. load data into PostgreSQL           scripts/load_data.py load
    2. collect model answers (resumable)   experiments/collect_answers.py
    3. calibrate thresholds on dev         experiments/calibrate.py
    4. replayed ablations                  experiments/replay.py
    5. live SQL runs (timing/cache/batch)  experiments/live.py
    6. planner experiments                 experiments/planner.py
    7. figures                             experiments/plots.py

Every step can be stopped and re-run; collect_answers.py and live.py skip
work that is already logged. Quick mode limits how many rows get model
answers (20 per dataset and split) and uses a 3-row-per-dataset live slice.
Results from quick mode use fewer rows, so they are much noisier.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(step, arguments):
    print("\n" + "=" * 70)
    print(step + ": python " + " ".join(arguments))
    print("=" * 70, flush=True)
    start = time.perf_counter()
    result = subprocess.run([sys.executable] + arguments, cwd=ROOT)
    minutes = (time.perf_counter() - start) / 60
    if result.returncode != 0:
        print(step + " FAILED after {:.1f} min (exit code {}). Fix the problem and rerun;"
              " finished work is kept.".format(minutes, result.returncode))
        sys.exit(result.returncode)
    print(step + " done in {:.1f} min".format(minutes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small subset for a fast check")
    parser.add_argument("--skip-live", action="store_true", help="skip live.py and planner.py")
    args = parser.parse_args()

    collect = ["experiments/collect_answers.py"]
    live = ["experiments/live.py"]
    if args.quick:
        collect += ["--per-dataset", "20"]
        live += ["--per-dataset", "3"]

    run("1/7 load data", ["scripts/load_data.py", "load"])
    run("2/7 collect answers", collect)
    run("3/7 calibrate", ["experiments/calibrate.py"])
    run("4/7 replay ablations", ["experiments/replay.py"])
    if not args.skip_live:
        run("5/7 live SQL runs", live)
        run("6/7 planner", ["experiments/planner.py"])
    run("7/7 figures", ["experiments/plots.py"])
    print("\nAll done. Results are in experiments/results/.")


if __name__ == "__main__":
    main()

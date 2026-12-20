"""Run the whole pipeline on synthetic data. No account, no key, no cost.
Command:  python run_demo.py
It works the same on Windows, macOS and Linux. Expect a few minutes on a laptop."""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
STEPS = [
    ["04_src/00_check_env.py"],
    ["04_src/make_demo_data.py"],
    ["04_src/02_build_person_weeks.py"],
    ["04_src/03_split.py"],
    ["04_src/04_simple_scores.py"],
    ["04_src/05_classical.py"],
    ["04_src/06_decision_aware.py"],
    ["04_src/06_decision_aware.py", "--decision", "allocation", "--seeds", "0", "--objectives", "reach"],
    ["04_src/07_allocate.py"],
    ["04_src/08_evaluate.py"],
    ["04_src/10_rebuild_baseline2.py"],
    ["04_src/11_expert_panel.py"],
    ["04_src/12_ratings.py"],
    ["04_src/13_integrity_report.py"],
    ["04_src/14_figures.py"],
]


def main():
    start = time.time()
    for n, step in enumerate(STEPS, start=1):
        print(f"\n===== Step {n} of {len(STEPS)}: python {' '.join(step)} =====", flush=True)
        t0 = time.time()
        if subprocess.run([sys.executable, *step], cwd=ROOT).returncode != 0:
            sys.exit(f"\nThe demo stopped at step {n}. Read the message above it, fix it, and run again.")
        print(f"(step took {time.time() - t0:.0f} seconds)", flush=True)
    mins, secs = divmod(int(time.time() - start), 60)
    print(f"\nDEMO FINISHED in {mins} min {secs} s. Every table and figure is stamped as synthetic.")
    print("Look in 06_results/tables and 06_results/figures.")
    print("Before your real run: delete 05_experiments/scores, 06_results/tables/* and 06_results/figures/*.")


if __name__ == "__main__":
    main()

"""Regenerate every number, table and figure in the report, end to end.

    python src/run_all.py

Steps (each script can also be run on its own):
  0. download_data.py     fetch data/ipl_json.zip if it is missing
  1. load_data.py         data description and data figures            (Iteration 2)
  2. simulate.py          simulation check with known truth            (Iteration 2)
  3. small_example.py     the hand-worked example in exact fractions   (Iteration 3)
  4. check_simulation.py  simulation test, stress test, assumptions    (Iteration 3)
  5. run_real.py          real data, library checks, verification      (Iteration 3)
  6. analysis.py          research questions, baselines, sensitivity   (final report)
  7. report_questions.py  numbers for the assigned report questions Q2-Q4 (final report)
Outputs: docs/report/generated/ (LaTeX tables and numbers) and figures/ (copied to docs/report/figures/).
"""
import shutil
import time

import analysis
import check_simulation
import download_data
import load_data
import report_questions
import run_real
import simulate
import small_example
from report_utils import FIG, GEN

STEPS = [("download data", download_data.download), ("describe data", load_data.describe),
         ("simulation check", simulate.iteration2_check), ("small example", small_example.main),
         ("simulation test", check_simulation.main), ("real data", run_real.main), ("final analysis", analysis.main),
         ("report questions", report_questions.main)]

if __name__ == "__main__":
    t0 = time.time()
    for name, fn in STEPS:
        t = time.time()
        print(f"\n===== {name} =====")
        fn()
        print(f"----- {name}: {time.time() - t:.1f} s")
    dest = GEN.parent / "figures"
    dest.mkdir(exist_ok=True)
    for png in FIG.glob("*.png"):
        shutil.copy(png, dest / png.name)
    print(f"\nAll done in {time.time() - t0:.0f} s. Figures copied to {dest}.")

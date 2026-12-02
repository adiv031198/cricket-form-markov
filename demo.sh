#!/bin/bash
# Live demo for the DS5020 presentation. Press Enter to move to the next step.
#   ./demo.sh            (run from anywhere; it moves into the repo folder itself)
# Works offline as long as data/ipl_json.zip is present.

cd "$(dirname "$0")" || exit 1

BOLD=$(tput bold 2>/dev/null); CYAN=$(tput setaf 6 2>/dev/null); GREEN=$(tput setaf 2 2>/dev/null)
YELLOW=$(tput setaf 3 2>/dev/null); RESET=$(tput sgr0 2>/dev/null)

pause() { echo; read -r -p "${YELLOW}[ Enter to continue ]${RESET} " _; }
title() { clear; echo "${BOLD}${CYAN}== $1 ==${RESET}"; echo "${CYAN}$2${RESET}"; echo; }

# --- checks before the audience sees anything ------------------------------------------------
if [ ! -x .venv/bin/python ]; then
  echo "No .venv here. Run once:  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1
fi
PY=.venv/bin/python
if [ ! -f data/ipl_json.zip ]; then
  echo "${YELLOW}Warning: data/ipl_json.zip is missing; step 3 will try to download it (needs internet).${RESET}"
fi
# Remember whether the outputs were clean, so we can put them back afterwards.
CLEAN=0
git diff --quiet -- figures docs/report 2>/dev/null && CLEAN=1

# --- 0. title -------------------------------------------------------------------------------------
title "Howzat? Testing cricket batting form with Markov chains" \
      "Every IPL match 2008-2026 (Cricsheet, 1,243 matches). Everything below is computed live."
echo "  Chain I : each innings is Fail (0-9), Start (10-29) or Big (30+); D = dropped (absorbing)"
echo "  Chain II: each ball is 0, 1, 2, 3, 4 or 6 runs; Out is absorbing"
pause

# --- 1. hand-worked example -----------------------------------------------------------------------
title "1. The method from scratch, on a 15-innings example" \
      "Counts -> P-hat -> P-hat^2 -> steady state by Gaussian elimination, in exact fractions"
"$PY" src/small_example.py > /tmp/howzat_small.txt 2>&1
sed -n '1,46p' /tmp/howzat_small.txt
pause

# --- 2. tests -------------------------------------------------------------------------------------
title "2. Our from-scratch functions checked against exact answers and NumPy" ""
"$PY" tests/test_methods.py
pause

# --- 3. full pipeline -----------------------------------------------------------------------------
title "3. The whole project, end to end" \
      "Data -> simulation checks -> real data -> research questions (full log: /tmp/howzat_run_all.log)"
"$PY" -u src/run_all.py 2>&1 | tee /tmp/howzat_run_all.log \
  | grep --line-buffered -E '^(=====|RQ|All done| +form gap)' \
  | sed -E "s/^(RQ.*| +form gap.*)/${GREEN}\1${RESET}/;s#Figures copied to .*#Every table and figure in the report regenerated.#"
pause

# --- 4. figures -----------------------------------------------------------------------------------
title "4. Results" \
      "RQ1: no form effect   RQ2: selectors do react to form   RQ3: chain only helps predict drops"
if [ -z "$DEMO_NO_OPEN" ]; then
  open figures/final_rq1.png figures/final_selection.png figures/final_oos.png
fi
echo "Opened figures/final_rq1.png, final_selection.png and final_oos.png"

# --- tidy up --------------------------------------------------------------------------------------
# run_all.py rewrites figures and tables (same results, tiny rounding differences); undo that so git stays clean.
if [ "$CLEAN" = 1 ]; then
  git restore -- figures docs/report 2>/dev/null
fi
echo; echo "${BOLD}Done. Questions?${RESET}"

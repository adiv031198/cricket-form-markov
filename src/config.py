"""Every parameter of the project in one place. Change a value here and rerun
`python src/run_all.py`; every table, figure and number in the report is regenerated."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ipl_json.zip"
DATA_URL = "https://cricsheet.org/downloads/ipl_json.zip"   # Cricsheet, ODC-By licence

# --- Chain I (innings level) -----------------------------------------------------------
FAIL_MAX = 9          # F = 0-9 runs   (T20: about a third of top-order innings each)
START_MAX = 29        # S = 10-29 runs, B = 30+
TOP_ORDER = 4         # batting positions 1-4 (they bat in almost every match)
MIN_INNINGS = 40      # pool: batters with at least this many top-order innings

# --- randomness and simulation -----------------------------------------------------------
SEED = 0              # np.random.default_rng(SEED) everywhere (course rule)
N_PERM = 1000         # within-batter permutations (form test)
N_PERM_SENS = 300     # permutations per setting in the sensitivity analysis
N_SIM = 20_000        # simulated paths

# --- out-of-sample evaluation ---------------------------------------------------------------
TRAIN_SEASONS = (2008, 2021)
TEST_SEASONS = (2022, 2026)
SMOOTH_ALPHA = 1.0    # add-one (Laplace) smoothing for predictive probabilities, so log(0) never occurs

# --- sensitivity analysis (one factor at a time around the defaults) ---------------------
SENS_THRESHOLDS = [(4, 24), (9, 29), (14, 34), (19, 49)]
SENS_MIN_INNINGS = [20, 40, 60]
SENS_TOP_ORDER = [3, 4, 5]

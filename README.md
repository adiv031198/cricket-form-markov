# Howzat? Testing Cricket Batting Form with Markov Chains

DS 5020 Linear Algebra and Probability for Data Science, Fall 2026, Dr. Fatema Nafa (Northeastern University)
**Team 1:** Aditya Vishwanath, Adithya Anand, Manavkrishna Manoj

Commentators say a batter is "in form" after a few good scores, cricket's version of the hot hand. We test
that claim on every IPL match from 2008 to 2026 by modelling a top-order batter's career as a Markov chain.

* **Chain I (innings level):** each innings is Fail (0–9 runs), Start (10–29) or Big (30+), and the absorbing
  state D means the batter is not in his team's next match.
* **Chain II (ball level):** each ball faced is 0, 1, 2, 3, 4 or 6 runs, and Out is absorbing.

Everything is implemented from scratch with NumPy (counting, matrix powers, Gaussian elimination, the
fundamental matrix); `numpy.linalg` and `scipy.stats` are used only to check our answers and for p-values.

## Main results

| Question | Answer |
|---|---|
| RQ1: Does the last innings change the next one? | No. Pr(Big next) is 0.418, 0.416 and 0.405 after F, S and B (χ² p = 0.25). Compared with each batter's own average, a Big score is followed by slightly *fewer* Big scores (within-batter permutation p = 0.026). |
| RQ2: Do selectors react to form? | Yes. A batter is dropped after 10.2% of Fails but 2.8% of Big scores (3.7×, z = 10.1), and moved out of the top four twice as often after a Fail. |
| RQ3: Does the chain predict unseen seasons better than baselines? | Only for selection. Trained on 2008–21 and tested on 2022–26, the chain is no better than the no-form baseline for the next innings, but clearly better for predicting drops. |

The conclusions hold under every setting in the sensitivity analysis (other run thresholds, pool sizes and top-order cutoffs).

## Repository layout

```
src/
  config.py            every parameter in one place (thresholds, seeds, splits, sensitivity grid)
  download_data.py     downloads data/ipl_json.zip from Cricsheet
  load_data.py         parses the zip into both chains; data description and figures
  methods.py           from-scratch functions (my_*), one per algorithm step, with the equation above each
  simulate.py          simulated data with known truth (Iteration 2 simulation check)
  small_example.py     the hand-worked example, step by step, in exact fractions
  check_simulation.py  recover the truth, compare with NumPy, error against T, stress test, assumption checks
  run_real.py          real data, library comparison, assumption checks, verification table
  analysis.py          final report: RQ1–RQ3, out-of-sample baselines, sensitivity analysis
  report_questions.py  numbers for the assigned report questions (smoothing, effect sizes, AIC/BIC)
  run_all.py           runs everything above in order
  report_utils.py      the course's report() helper and LaTeX writers
tests/test_methods.py  unit tests against exact answers and NumPy
data/                  raw data (not in Git; see data/README.md)
figures/               every figure in the report, written by the scripts
docs/                  Iteration 2 and 3 reports, final report PDF, project plan (Excel)
```

## Setup

Python 3.9 or newer.

```bash
git clone https://github.com/adiv031198/cricket-form-markov.git
cd cricket-form-markov
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Cricsheet ball-by-ball records of every Indian Premier League match (<https://cricsheet.org/downloads/>,
JSON format), released under the Open Data Commons Attribution License (ODC-By). The analysis used the archive
with 1,243 matches from 2008-04-18 to 2026-05-31. Download it with:

```bash
python src/download_data.py
```

`run_all.py` also downloads it if it is missing. The zip is read directly; nothing needs to be unzipped or
cleaned by hand. A newer Cricsheet download may contain more matches and change the numbers slightly.

## Reproduce every result

```bash
python src/run_all.py        # about a minute
python -m pytest tests       # or: python tests/test_methods.py
```

`run_all.py` writes every table and number used in the report to `docs/report/generated/` and every figure
to `figures/`. All randomness uses `np.random.default_rng(0)` (`config.SEED`), so every run gives the same
numbers. Each script also runs on its own, for example `python src/analysis.py`.

## Method in brief

1. Count transitions n_ij within each sequence, never across two (one innings for Chain II; consecutive
   team matches in one season for Chain I).
2. Estimate P̂_ij = n_ij / n_i (maximum likelihood with a Lagrange multiplier per row).
3. n-step probabilities by repeated squaring, P^n.
4. Steady state from (Pᵀ − I)πᵀ = 0 with one row replaced by Σπ_i = 1, by Gaussian elimination with partial pivoting.
5. Fundamental matrix N = (I − Q)⁻¹, expected time to absorption t = N1, absorption probabilities B = NR.
6. Checks: the Markov property (second-order test), time homogeneity, pooling across batters and
   non-informative censoring, each run first on simulated data where it must pass.
7. Final analysis: a within-batter permutation test for form, add-one smoothed predictive models compared by
   log-loss and Brier score on held-out seasons, and a one-factor-at-a-time sensitivity analysis.

## Team and contributions

| Member | Main contributions |
|---|---|
| Aditya Vishwanath | Data pipeline (`load_data.py`, `download_data.py`), real-data analysis (`run_real.py`), assumption checks, results and interpretation |
| Adithya Anand | Derivations (Q1–Q5), hand-worked example (`small_example.py`), simulation design (`simulate.py`), report write-up |
| Manavkrishna Manoj | From-scratch methods (`methods.py`), verification and stress tests (`check_simulation.py`), final analysis and tests |

## How we work on the repository

All code was written jointly by the three team members in in-person working sessions. Commits were pushed from one account (adiv031198) for convenience, so the GitHub history does not reflect individual authorship; see the contributions table in the final report.

```bash
git checkout -b feature/short-name
# ...edit, then
git add <files> && git commit -m "What changed and why"
git push -u origin feature/short-name      # then open a pull request on GitHub
```

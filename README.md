# Do pre-war buildings still sell at a premium? NYC property sales, 2016-2025

CSE558 Data Science (Monsoon 2026) project, **Team Amigos**: data preparation and hypothesis tests
(midterm), then a price model whose training we make tractable with sampling and coresets (end-term).
Reports: midterm [`report/main.pdf`](report/main.pdf), end-term [`report/endterm.pdf`](report/endterm.pdf).

## Data

* **Source:** NYC Department of Finance, *NYC Citywide Annualized Calendar Sales Update*
  (NYC Open Data, dataset `w2pb-icbu`), downloaded 20 Oct 2026.
* **Size:** 845,607 sales x 29 columns. One row = one recorded sale of one tax lot.
* **Frozen copy:** [`data/raw/NYC_Citywide_Annualized_Calendar_Sales_Update.zip`](data/raw/NYC_Citywide_Annualized_Calendar_Sales_Update.zip).
  The city keeps updating the dataset, so always use this copy; the code checks its SHA-256
  (`data/raw/SHA256.txt`) and stops on any other file.

## Results (30% confirmation set, alpha = 0.05)

| Test | Question | Result |
|---|---|---|
| T1 | Within the same neighbourhood and building type, do pre-war buildings sell for more per sq ft? | **No meaningful premium:** +0.4% (95% CI -1.7% to +2.6%), paired t, p = 0.35. The 7% citywide gap is location, not age. |
| T2 | After the 2019 mansion tax at $2M, do more deals land just below $2M? | **Yes:** 47% -> 70% of nearby deals sit just below $2M (z = 7.41). No change at $1.5M or $2.5M, where the tax did not step. |
| T3 | Holding building type fixed, do boroughs differ in $0 ownership transfers? | **Yes, but not Manhattan:** its low share is explained by its condos and co-ops; the Bronx and Staten Island are about 5 pp below expectation (chi-square). |
| T4 | Do buildings with shops sell at a different price per sq ft? | **Yes, about 15% less** (95% CI -19.5% to -11.2%), paired t. |

## End-term: predicting price, and training on a summary

* **Problem:** predict log sale price of a market deal. **Split (fixed, time-ordered):** train on sales
  2016-2023 (437,137 deals), test on 2024-2025 (94,775). Size after encoding: 531,912 x 525 = 279M cells.
* **Model:** ridge regression (lambda = 1, tuned on 2023 within the training set): test RMSE 0.703,
  R2 0.449, 0.69 s to train. Plain least squares: RMSE 0.703, R2 0.449; predicting the mean: RMSE 0.962.
* **Summaries (rows), 6 sizes x 5 seeds, medians:** leverage-score sampling and a sensitivity coreset,
  each against uniform sampling. At 20,000 rows (4.6% of training) the coreset is within 0.8% of the full
  model's test RMSE (0.708 vs 0.703), its training-loss gap is 0.015 vs uniform's 0.039, and it is
  3.4x faster end to end (times from the last run). Details: `reports/ml_models.md`, `reports/ml_scaling.md`, figures f14-f19.

## How to run

```bash
pip install -r requirements.txt
```

```bash
python -m zipfile -e data/raw/NYC_Citywide_Annualized_Calendar_Sales_Update.zip data/raw/
```

```bash
python run_all.py
```

Takes about 4 minutes. Every number regenerates identically (tested on Python 3.10), except the
measured training times in the end-term reports, which vary slightly between runs.

## What is where

| Path | Contents |
|---|---|
| `src/01_audit_raw.py` | Checks the raw file and counts its problems |
| `src/02_clean.py` | Cleaning rules (flags rather than deletions) |
| `src/03_split.py` | 70% exploration / 30% confirmation split, seed 42 |
| `src/04_tables.py` | Before/after table, size check, data dictionary |
| `src/05_eda.py` | EDA figures, exploration set only |
| `src/06_tests.py` | The four hypothesis tests, confirmation set only |
| `src/07_ml_features.py` | End-term design matrix and the fixed 2016-23 / 2024-25 split |
| `src/08_ml_models.py` | Full ridge model (lambda tuned on training data) vs plain least squares and the mean |
| `src/09_ml_scaling.py` | Experiment loop: 6 sizes x 5 seeds, uniform vs leverage vs coreset; tables and Plots 1-5 |
| `src/ml_sampling.py` | Uniform sampling and leverage-score sampling (sketch, SVD, JL projection) |
| `src/ml_coreset.py` | Sensitivity coreset: rough models and sensitivities |
| `src/common.py`, `src/ml_common.py` | Shared paths, seed and settings; ridge fit and loss F |
| `reports/` | Tables and logs; `test_plan.md` (written before testing), `test_results.md`, `data_dictionary.md`, `ml_*.md` |
| `figures/` | All figures (PDF for the report, PNG for viewing) |
| `report/` | The reports: midterm (`main.tex/.pdf`) and end-term (`endterm.tex/.pdf`) |

## Team

| Member | Roll no. | Part |
|---|---|---|
| Raghav | 2024450 | Dataset, raw audit and size check; README |
| Amit | 2024064 | Cleaning, multi-lot rule and the 70/30 split; before and after |
| Harsh | 2024236 | EDA figures and problem statements |
| Bhudeep | 2024154 | Test plan; Tests 1-2 |
| Parth | 2024406 | Tests 3-4; limitations and report |

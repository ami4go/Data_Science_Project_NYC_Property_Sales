# NYC property sales, 2016-2025: hypothesis tests, and a price model trained on 5% of the data

CSE558 Data Science (IIIT-Delhi, Monsoon 2026) project by **Team Amigos**.

* **Midterm:** clean the data and test four hypotheses about NYC property prices.
  Report: [`report/midterm.pdf`](report/midterm.pdf).
* **End-term:** predict the sale price, then train the same model on a small weighted sample of the
  rows (leverage-score sampling and a sensitivity coreset) and measure what it costs in accuracy and
  saves in time. Report: [`report/endterm.pdf`](report/endterm.pdf).

## Data

* **Source:** NYC Department of Finance, [*NYC Citywide Annualized Calendar Sales Update*](https://data.cityofnewyork.us/City-Government/NYC-Citywide-Annualized-Calendar-Sales-Update/w2pb-icbu)
  (NYC Open Data, dataset `w2pb-icbu`), downloaded 20 Oct 2026.
* **Size:** 845,607 sales x 29 columns. One row = one recorded sale of one tax lot.
* **Frozen copy:** [`data/raw/NYC_Citywide_Annualized_Calendar_Sales_Update.zip`](data/raw/NYC_Citywide_Annualized_Calendar_Sales_Update.zip).
  The city keeps updating the dataset, so always use this copy; the code checks its SHA-256
  (`data/raw/SHA256.txt`) and stops on any other file.

## Midterm results (30% confirmation set, alpha = 0.05)

| Test | Question | Result |
|---|---|---|
| T1 | Within the same neighbourhood and building type, do pre-war buildings sell for more per sq ft? | **No meaningful premium:** +0.4% (95% CI -1.7% to +2.6%), paired t, p = 0.35. The 7% citywide gap is location, not age. |
| T2 | After the 2019 mansion tax at $2M, do more deals land just below $2M? | **Yes:** 47% -> 70% of nearby deals sit just below $2M (z = 7.41). No change at $1.5M or $2.5M, where the tax did not step. |
| T3 | Holding building type fixed, do boroughs differ in $0 ownership transfers? | **Yes, but not Manhattan:** its low share is explained by its condos and co-ops; the Bronx and Staten Island are about 5 pp below expectation (chi-square). |
| T4 | Do buildings with shops sell at a different price per sq ft? | **Yes, about 15% less** (95% CI -19.5% to -11.2%), paired t. |

<img src="figures/f13_test_results.png" width="520" alt="Effect sizes and confidence intervals of the four hypothesis tests">

## End-term results

**Problem:** predict the log sale price of a market deal (531,912 deals; 525 columns after encoding,
279M cells). **Split, fixed and time-ordered:** train on 2016-2023 (437,137 deals), test on 2024-2025
(94,775). The test set is only scored, never used for tuning or sampling.

**Model:** ridge regression, lambda = 1 tuned on 2023 inside the training years.

| Full model | Test RMSE (log price) | Test R2 | Training time |
|---|---:|---:|---:|
| Ridge regression | 0.703 | 0.449 | 0.69 s |
| Plain least squares | 0.703 | 0.449 | 0.75 s |
| Predict the mean | 0.962 | 0 | - |

**Summaries:** rows sampled at 6 sizes (1K-50K), each repeated 5 times with new seeds; medians shown.

| At 20,000 rows (4.6%) | Test RMSE | Training-loss gap | Build + train | Speed-up |
|---|---:|---:|---:|---:|
| Uniform sampling (baseline) | 0.712 | 0.039 | 0.032 s | 21.5x |
| Leverage-score sampling | 0.710 | 0.026 | 0.489 s | 1.4x |
| **Sensitivity coreset** | **0.708** | **0.015** | **0.199 s** | **3.4x** |

The 20K coreset is within 0.8% of the full model's test RMSE, 3.4x faster end to end, and its
training-loss gap is 2.7x smaller than uniform's. Times vary slightly from run to run.

| Plot 1: test RMSE vs rows kept | Plot 2: time vs rows kept |
|---|---|
| <img src="figures/f14_plot1_test_rmse.png" alt="Plot 1: test RMSE against summary size for uniform, leverage and coreset"> | <img src="figures/f15_plot2_time.png" alt="Plot 2: training and build time against summary size"> |
| **Plot 3: training-loss gap, coreset vs uniform** | **Plot 5: parameter difference, coreset vs uniform** |
| <img src="figures/f17_plot3_train_gap.png" alt="Plot 3: training loss gap against summary size"> | <img src="figures/f19_plot5_param_diff.png" alt="Plot 5: relative parameter difference against summary size"> |

Details: [`reports/ml_models.md`](reports/ml_models.md), [`reports/ml_scaling.md`](reports/ml_scaling.md), figures f14-f19.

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

Runs all nine steps in about 4 minutes (tested on Python 3.10). Every number regenerates
identically except the measured training times.

## What is where

| Path | Contents |
|---|---|
| **Midterm** | |
| `src/01_audit_raw.py` | Checks the raw file and counts its problems |
| `src/02_clean.py` | Cleaning rules (flags rather than deletions) |
| `src/03_split.py` | 70% exploration / 30% confirmation split, seed 42 |
| `src/04_tables.py` | Before/after table, size check, data dictionary |
| `src/05_eda.py` | EDA figures, exploration set only |
| `src/06_tests.py` | The four hypothesis tests, confirmation set only |
| **End-term** | |
| `src/07_ml_features.py` | Design matrix and the fixed 2016-23 / 2024-25 split |
| `src/08_ml_models.py` | Full ridge model (lambda tuned on training data) vs least squares and the mean |
| `src/ml_sampling.py` | Uniform and leverage-score sampling (sparse sketch, SVD, JL projection) |
| `src/ml_coreset.py` | Sensitivity coreset: rough models and sensitivities |
| `src/09_ml_scaling.py` | Experiment loop (6 sizes x 5 seeds), result tables and Plots 1-5 |
| **Shared** | |
| `src/common.py`, `src/ml_common.py` | Paths, seed and plot style; ridge fit and training loss |
| `run_all.py` | Runs steps 01-09 in order |
| `reports/` | Tables and logs: `test_plan.md` (written before testing), `test_results.md`, `data_dictionary.md`, `ml_*.md`, `run_log.txt` |
| `figures/` | All figures: f00-f13 midterm, f14-f19 end-term (PDF for the reports, PNG for viewing) |
| `report/` | The two reports as PDF: `midterm.pdf` and `endterm.pdf` |

## Team

| Member | Roll no. | Midterm | End-term |
|---|---|---|---|
| Parth | 2024406 | Tests 3-4; limitations and report | Design matrix, encoding and the time split; pipeline runner |
| Amit | 2024064 | Cleaning, multi-lot rule and the 70/30 split; before and after | Ridge model, lambda tuning, least-squares comparison; fitting code |
| Bhudeep | 2024154 | Test plan; Tests 1-2 | Uniform and leverage-score sampling, timing; Plots 1-2 |
| Raghav | 2024450 | Dataset, raw audit and size check; README | Coreset: rough models, sensitivities, sampling; Plots 3-5 |
| Harsh | 2024236 | EDA figures and problem statements | Experiment loop, result tables; conclusion, README, report |

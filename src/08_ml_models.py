"""Step 8 - the full model and a comparison model, on the fixed time split.

* Ridge regression of log price (our model). The penalty lam is tuned on the TRAINING set only:
  fit on 2016-2022, score on 2023, pick the lowest RMSE; then refit on all of 2016-2023.
* Comparison: plain least squares (lam = 0, the maximum-likelihood fit; Lectures 22, 24, 25 solve
  this problem) and a predict-the-mean baseline. The one-hot blocks plus the intercept make A'A
  singular, so least squares takes the minimum-norm solution of the normal equations.
Test 2024-2025 is used only for scoring. Writes reports/ml_models.{csv,md} and the full ridge
fit (coefficients, lam, T_full) to data/processed/ml_full_ridge.npz for step 9.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import PROCESSED, REPORTS, SEED  # noqa: E402
from ml_common import F, ML_NPZ, fit_ridge, load_design, metrics, timed_fit  # noqa: E402

LAMBDAS = [0.01, 0.1, 1, 10, 100, 1000, 10000]
N_TIMING = 5


def main():
    Xtr, ytr, Xte, yte, names = load_design()
    year = np.load(ML_NPZ)["year_tr"]

    # ---- tune lam on the training set (validation = its last year, 2023)
    fit_rows, val_rows = year <= 2022, year == 2023
    tune = []
    for lam in LAMBDAS:
        c = fit_ridge(Xtr[fit_rows], ytr[fit_rows], lam=lam)
        tune.append((lam, metrics(Xtr[val_rows], ytr[val_rows], c)["rmse"]))
    lam = min(tune, key=lambda t: t[1])[0]
    print("lambda tuning (validation RMSE on 2023):", ", ".join(f"{l:g}: {r:.4f}" for l, r in tune), "->", lam)

    # ---- full ridge on all training rows; T_full = median of 5 timed fits
    times = []
    for _ in range(N_TIMING):
        coef, t = timed_fit(Xtr, ytr, lam=lam)
        times.append(t)
    t_full = float(np.median(times))
    opt = F(Xtr, ytr, coef, lam)
    m_tr, m_te = metrics(Xtr, ytr, coef), metrics(Xte, yte, coef)
    np.savez(PROCESSED / "ml_full_ridge.npz", coef=coef, lam=lam, t_full=t_full, opt=opt)

    # ---- comparison: plain least squares (no penalty), minimum-norm solution of A'A x = A'y
    t0 = time.perf_counter()
    G = (Xtr.T @ Xtr).toarray()
    ls_coef = np.linalg.lstsq(G, Xtr.T @ ytr, rcond=None)[0]
    t_ls = time.perf_counter() - t0
    ls_te = metrics(Xte, yte, ls_coef)
    small = np.random.default_rng(SEED).choice(Xtr.shape[0], size=1000, replace=False)
    rank_small = np.linalg.matrix_rank((Xtr[small].T @ Xtr[small]).toarray())
    base_rmse = float(np.sqrt(np.mean((yte - ytr.mean()) ** 2)))

    rows = [
        {"model": f"Ridge regression (lambda = {lam:g}), full training set", "test_rmse": m_te["rmse"],
         "test_r2": m_te["r2"], "train_rmse": m_tr["rmse"], "train_time_s": t_full, "parameters": len(coef)},
        {"model": "Least squares (lambda = 0), full training set", "test_rmse": ls_te["rmse"],
         "test_r2": ls_te["r2"], "train_rmse": metrics(Xtr, ytr, ls_coef)["rmse"], "train_time_s": t_ls,
         "parameters": len(ls_coef)},
        {"model": "Baseline: predict the training mean", "test_rmse": base_rmse, "test_r2": 0.0,
         "train_rmse": np.nan, "train_time_s": 0.0, "parameters": 1},
    ]
    pd.DataFrame(rows).to_csv(REPORTS / "ml_models.csv", index=False, float_format="%.6g")
    md = ["# Full models (train 2016-2023, test 2024-2025; response = log sale price)", "",
          "| Model | Test RMSE (log) | Test R2 | Training time |", "|---|---:|---:|---:|"]
    md += [f"| {r['model']} | {r['test_rmse']:.4f} | {r['test_r2']:.4f} | {r['train_time_s']:.2f} s |" for r in rows]
    md += ["", f"* Lambda tuned on the training set only (fit 2016-2022, validate 2023): "
               + ", ".join(f"{l:g} -> {r:.4f}" for l, r in tune) + f"; chosen {lam:g}.",
           f"* Ridge: {len(coef)} parameters; train RMSE {m_tr['rmse']:.4f}; full-model training loss "
           f"opt = F(P, x*) = {opt:.5f}; T_full = {t_full:.3f} s (median of {N_TIMING} fits).",
           f"* A test RMSE of r on the log scale means a typical miss of about x{np.exp(m_te['rmse']):.2f} "
           f"(ridge) / x{np.exp(ls_te['rmse']):.2f} (least squares) on the price.",
           f"* Least squares on a 1,000-row uniform sample: A'A has rank "
           f"{rank_small} of {len(coef)}, so it has no "
           f"unique solution; the ridge penalty makes every summary solvable."]
    (REPORTS / "ml_models.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

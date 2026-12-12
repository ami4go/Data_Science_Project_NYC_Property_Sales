# Full models (train 2016-2023, test 2024-2025; response = log sale price)

| Model | Test RMSE (log) | Test R2 | Training time |
|---|---:|---:|---:|
| Ridge regression (lambda = 1), full training set | 0.7027 | 0.4493 | 0.69 s |
| Least squares (lambda = 0), full training set | 0.7027 | 0.4492 | 0.75 s |
| Baseline: predict the training mean | 0.9617 | 0.0000 | 0.00 s |

* Lambda tuned on the training set only (fit 2016-2022, validate 2023): 0.01 -> 0.6610, 0.1 -> 0.6610, 1 -> 0.6610, 10 -> 0.6616, 100 -> 0.6702, 1000 -> 0.7100, 10000 -> 0.7846; chosen 1.
* Ridge: 525 parameters; train RMSE 0.6357; full-model training loss opt = F(P, x*) = 0.40459; T_full = 0.686 s (median of 5 fits).
* A test RMSE of r on the log scale means a typical miss of about x2.02 (ridge) / x2.02 (least squares) on the price.
* Least squares on a 1,000-row uniform sample: A'A has rank 282 of 525, so it has no unique solution; the ridge penalty makes every summary solvable.

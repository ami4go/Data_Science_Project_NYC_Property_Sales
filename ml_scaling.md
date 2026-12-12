# Scaling ridge training with summaries (medians of 5 repetitions)

* Full model: test RMSE 0.7027, test R2 0.4493, T_full = 0.686 s, opt = F(P, x*) = 0.40459; its own test gap |F(P_test, x*)/opt - 1| = 0.2264.
* Rough models (coreset): 5 ridge fits on uniform samples of 2,000 rows per repetition; worst alpha_t = F(P, x_t)/opt: median 1.400, range 1.281-1.548.
* Total sensitivity S = sum s_i: median 2.88 (range 2.77-3.02); n = 437,137.
* Sensitivity distribution (one run, m = 10K): s_i/S min 7.96e-07, median 1.24e-06, 99th pct 2.03e-05, max 1.71e-04; uniform would be 2.29e-06. The top 1% of points carry 15.5% of the probability.
* Log-log slopes vs m (median curves): train gap uniform -0.85, coreset -1.24; parameter difference uniform -0.11, coreset -0.24.

## Medians by size

| m | Method | Test RMSE | Test R2 | Train gap | Test gap | Param diff | T_build (s) | T_train (s) | Speed-up |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | coreset | 0.8895 | 0.1175 | 0.7769 | 0.9623 | 0.7456 | 0.151 | 0.007 | 4.3x |
| 1,000 | leverage | 0.9001 | 0.0962 | 0.8352 | 1.0129 | 0.7121 | 0.474 | 0.007 | 1.4x |
| 1,000 | uniform | 0.8490 | 0.1960 | 0.5103 | 0.7863 | 0.6654 | 0.000 | 0.007 | 93.8x |
| 2,000 | coreset | 0.7677 | 0.3426 | 0.2589 | 0.4649 | 0.6519 | 0.156 | 0.008 | 4.2x |
| 2,000 | leverage | 0.8113 | 0.2658 | 0.3882 | 0.6353 | 0.4877 | 0.459 | 0.009 | 1.5x |
| 2,000 | uniform | 0.7775 | 0.3257 | 0.2497 | 0.4989 | 0.6214 | 0.000 | 0.009 | 71.2x |
| 5,000 | coreset | 0.7209 | 0.4203 | 0.0770 | 0.2915 | 0.5580 | 0.155 | 0.012 | 4.1x |
| 5,000 | leverage | 0.7332 | 0.4004 | 0.1063 | 0.3356 | 0.2594 | 0.478 | 0.012 | 1.4x |
| 5,000 | uniform | 0.7392 | 0.3905 | 0.1145 | 0.3555 | 0.5674 | 0.000 | 0.012 | 56.9x |
| 10,000 | coreset | 0.7109 | 0.4363 | 0.0342 | 0.2563 | 0.4719 | 0.160 | 0.017 | 3.9x |
| 10,000 | leverage | 0.7202 | 0.4215 | 0.0592 | 0.2887 | 0.1655 | 0.463 | 0.017 | 1.4x |
| 10,000 | uniform | 0.7249 | 0.4139 | 0.0729 | 0.3046 | 0.5537 | 0.000 | 0.019 | 36.1x |
| 20,000 | coreset | 0.7082 | 0.4406 | 0.0145 | 0.2472 | 0.3874 | 0.170 | 0.029 | 3.4x |
| 20,000 | leverage | 0.7096 | 0.4384 | 0.0258 | 0.2508 | 0.1282 | 0.463 | 0.026 | 1.4x |
| 20,000 | uniform | 0.7119 | 0.4347 | 0.0388 | 0.2591 | 0.4704 | 0.001 | 0.031 | 21.5x |
| 50,000 | coreset | 0.7051 | 0.4455 | 0.0062 | 0.2356 | 0.2825 | 0.172 | 0.061 | 2.9x |
| 50,000 | leverage | 0.7066 | 0.4432 | 0.0093 | 0.2400 | 0.0767 | 0.492 | 0.051 | 1.3x |
| 50,000 | uniform | 0.7063 | 0.4436 | 0.0169 | 0.2388 | 0.4388 | 0.002 | 0.066 | 10.1x |

"""Sensitivity coreset for step 9 (Lectures 24-25; end-term guideline steps 1-2).

Five rough models, each the same ridge fitted on a small uniform sample, give every point the
sensitivity s_i = max_t [ f_i(x_t) / sum_j f_j(x_t) + 1/n ]; sampling uses p_i = s_i / S.
Returns the probabilities, the raw sensitivities and the worst alpha_t = F(P, x_t) / opt.
"""
import numpy as np

from ml_common import F, point_losses, timed_fit

ROUGH_N = 2_000          # uniform sample size for each rough model
N_ROUGH = 5              # number of rough models (five seeds)


def coreset_probs(X, y, lam, opt, rng):
    n = X.shape[0]
    s = np.zeros(n)
    alphas = []
    for _ in range(N_ROUGH):
        rows = rng.choice(n, size=ROUGH_N, replace=False)
        xt, _ = timed_fit(X[rows], y[rows], np.full(ROUGH_N, n / ROUGH_N), lam)
        f = point_losses(X, y, xt)
        s = np.maximum(s, f / f.sum() + 1.0 / n)
        alphas.append(F(X, y, xt, lam) / opt)
    return s / s.sum(), s, max(alphas)

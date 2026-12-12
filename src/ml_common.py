"""Shared pieces for the end-term ML steps (07-09): the design matrix, weighted ridge and its loss.

Model: ridge regression of log(sale price). Training loss on a point set P with weights w:
    F(P, w, x) = ( sum_i w_i (y_i - a_i.x)^2 + lam * ||x without intercept||^2 ) / sum_i w_i
i.e. the mean squared error plus the ridge penalty spread over the points, so F is comparable
between the training set, a weighted summary and the test set. Point i's loss: f_i(x) = (y_i - a_i.x)^2.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from common import PROCESSED

ML_NPZ = PROCESSED / "ml_design.npz"
ML_META = PROCESSED / "ml_design_meta.npz"
TRAIN_LAST_YEAR = 2023   # train 2016-2023, test 2024-2025 (time-ordered data: earlier -> later)


def load_design():
    z = np.load(ML_NPZ, allow_pickle=False)
    Xtr = sp.csr_matrix((z["tr_data"], z["tr_indices"], z["tr_indptr"]), shape=tuple(z["tr_shape"]))
    Xte = sp.csr_matrix((z["te_data"], z["te_indices"], z["te_indptr"]), shape=tuple(z["te_shape"]))
    meta = np.load(ML_META, allow_pickle=True)
    return Xtr, z["ytr"], Xte, z["yte"], list(meta["names"])


def penalty(d):
    """Ridge penalises every coefficient except the intercept (column 0)."""
    p = np.ones(d)
    p[0] = 0.0
    return p


def fit_ridge(X, y, w=None, lam=1.0):
    """Weighted ridge via the normal equations: (X'WX + lam*P) x = X'Wy."""
    if w is None:
        Xw, yw = X, y
    else:
        Xw, yw = sp.diags(w) @ X, w * y
    G = (X.T @ Xw).toarray()
    G[np.diag_indices_from(G)] += lam * penalty(X.shape[1])
    b = X.T @ yw
    return cho_solve(cho_factor(G, lower=True, check_finite=False), b, check_finite=False)


def timed_fit(X, y, w=None, lam=1.0):
    t0 = time.perf_counter()
    coef = fit_ridge(X, y, w, lam)
    return coef, time.perf_counter() - t0


def point_losses(X, y, coef):
    r = y - X @ coef
    return r * r


def F(X, y, coef, lam, w=None):
    """Mean training loss F(P, w, x) (see module docstring)."""
    f = point_losses(X, y, coef)
    reg = lam * float(np.sum(penalty(len(coef)) * coef * coef))
    if w is None:
        return (f.sum() + reg) / len(y)
    return (np.dot(w, f) + reg) / w.sum()


def metrics(X, y, coef):
    pred = X @ coef
    sse = float(np.sum((y - pred) ** 2))
    return {"rmse": np.sqrt(sse / len(y)), "r2": 1 - sse / float(np.sum((y - y.mean()) ** 2))}


def draw(p, m, rng):
    """m draws with replacement, probabilities p; returns unique rows and weights sum 1/(m p_i)."""
    idx = rng.choice(len(p), size=m, replace=True, p=p)
    rows, counts = np.unique(idx, return_counts=True)
    return rows, counts / (m * p[rows])

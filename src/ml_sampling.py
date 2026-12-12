"""Row summaries for step 9: uniform sampling (the baseline) and leverage-score sampling.

* uniform  - m draws uniformly with replacement, each draw weight n/m (Lecture 24)
* leverage - p_i proportional to the leverage score of row i of D = [A y], the least-squares
             sensitivity (Lecture 25), approximated from a sketch (Lectures 18-19, 22)
"""
import numpy as np
import scipy.sparse as sp

SKETCH_ROWS = 5_000      # rows of the sparse sketch S (one +-1 per column)
SKETCH_COLS = 32         # JL Gaussian projection width for the row lengths


def uniform_summary(n, m, rng):
    """m uniform draws with replacement; each draw weight n/m."""
    rows, counts = np.unique(rng.integers(0, n, size=m), return_counts=True)
    return rows, counts * (n / m)


def leverage_probs(D, rng):
    """Approximate leverage scores of D = [A y] (Lecture 25), normalised to probabilities.

    Exact: l_i = ||U_i||^2 for the thin SVD D = U Sigma V'. Fast: sketch D to SKETCH_ROWS rows with
    a sparse S (one random +-1 per column, Lecture 22) and take the thin SVD of SD through its
    small Gram matrix (SD)'(SD) = V Sigma^2 V'. Then D V_r Sigma_r^-1 has nearly orthonormal
    columns; its row lengths are estimated with a JL Gaussian projection (Lectures 18-19).
    """
    n = D.shape[0]
    S = sp.csr_matrix((rng.choice([-1.0, 1.0], n), (rng.integers(0, SKETCH_ROWS, n), np.arange(n))),
                      shape=(SKETCH_ROWS, n))
    SD = (S @ D).toarray()
    sig2, V = np.linalg.eigh(SD.T @ SD)
    keep = sig2 > sig2.max() * 1e-12                        # rank of D (one-hot blocks + intercept)
    R_inv = V[:, keep] / np.sqrt(sig2[keep])                # D R_inv ~ U (orthonormal columns)
    Omega = rng.standard_normal((R_inv.shape[1], SKETCH_COLS)) / np.sqrt(SKETCH_COLS)
    Z = D @ (R_inv @ Omega)
    lev = np.einsum("ij,ij->i", Z, Z)
    return lev / lev.sum()

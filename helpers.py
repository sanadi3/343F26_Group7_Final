# ECSE 343 group project (Fall 2026) -- helpers.py
#
# Problem 3: training data and the linear regression solvers.  Fill in the
# TODO functions, keep names and return values.  Rename to group_X_helpers.py
# when you hand it in and fix the import line below accordingly.

import pickle
import numpy as np
from circuit import dc_sweep, measure, house_lstsq, RC_RANGE, RE_RANGE

NOISE_STD = 0.02      # same noise level as measurements.csv (V and mA)


def create_dataset(N, noise_std=NOISE_STD, seed=0, path=None):
    """TODO 3(a). N simulated boards.

    Return a dict with
        'Y'        N x 51 x 4, noisy sweeps (same columns as measure)
        'Y_clean'  N x 51 x 4, without noise
        'theta'    N x 2, columns ln R_C and ln R_E
    and pickle it to `path` if a path is given.
    """
    rng = np.random.default_rng(seed)

    # ln R uniform over the search ranges
    lo = np.log([RC_RANGE[0], RE_RANGE[0]])
    hi = np.log([RC_RANGE[1], RE_RANGE[1]])
    theta = rng.uniform(lo, hi, size=(N, 2))

    # to simulate each board
    Y_clean = []
    for ln_RC, ln_RE in theta:
        R_C, R_E = np.exp(ln_RC), np.exp(ln_RE)
        X, _ = dc_sweep(R_C, R_E)
        Y_clean.append(measure(X, R_C))
    Y_clean = np.array(Y_clean)

    # independent, std noise_std on every value
    Y = Y_clean + rng.normal(0.0, noise_std, size=Y_clean.shape)

    data = {'Y': Y, 'Y_clean': Y_clean, 'theta': theta}
    if path is not None:
        with open(path, "wb") as fh:
            pickle.dump(data, fh)
    return data


def load_dataset(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def features(Y, cols=(0, 1, 2, 3)):
    # flatten the chosen columns of each sweep into one row (works for a single sweep too)
    Y = np.asarray(Y)
    if Y.ndim == 2:
        Y = Y[None]
    return Y[:, :, list(cols)].reshape(len(Y), -1)


def split(n, frac_train=0.8, seed=0):
    # random train / test indices
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(frac_train * n))
    return idx[:k], idx[k:]


def design_matrix(F, mu, sd):
    # standardize with the training mean/std and put the intercept column in front
    return np.column_stack([np.ones(len(F)), (F - mu) / sd])


def rms_log_error(theta_pred, theta_true):
    """TODO 3(b). RMS of (pred - true) for each column, returns shape (2,)."""
    err = np.asarray(theta_pred) - np.asarray(theta_true)
    return np.sqrt(np.mean(err ** 2, axis=0))


def fit_linear_qr(A, T):
    """TODO 3(b). Weights W (p x 2) minimizing ||A W - T||_F, via house_lstsq
    on each column of T."""
    return np.column_stack([house_lstsq(A, T[:, j]) for j in range(T.shape[1])])

def _start(A, T): #helper extra to help build the starting guess
    W = np.zeros((A.shape[1], T.shape[1]))
    W[0] = T.mean(axis=0)
    return W

def fit_linear_gd(A, T, n_iter=5000, record=(100, 1000, 5000)):
    """TODO 3(b). Same weights by gradient descent, fixed step 1/L as in the
    handout.  Start from W = 0 except the intercept row = mean of T.

    Return (W, snaps) where snaps[k] is a copy of W after k iterations, for
    each k in `record`.
    """
    n = A.shape[0]
    L = np.linalg.norm(A, 2) ** 2 / n  # Lipschitz constant of the gradient
    alpha = 1.0 / L
    W = _start(A, T)
    snaps = {}
    for k in range(1, n_iter + 1):
        W = W - alpha * (A.T @ (A @ W - T)) / n
        if k in record:
            snaps[k] = W.copy()
    return W, snaps


def fit_linear_gs(A, T, n_iter=5000, record=(100, 1000, 5000)):
    """TODO 3(b). Same weights by Gauss-Seidel on (A^T A / n) W = A^T T / n,
    one sweep over all rows of W per iteration, both columns of T at once.
    Same start and same return values as fit_linear_gd.
    """
    n = A.shape[0]
    M = A.T @ A/n
    B = A.T @ T/n
    p = M.shape[0]
    W = _start(A,T)
    snaps = {}

    for k in range(1, n_iter + 1):
        for i in range(p):
            W[i] = (B[i] - M[i] @ W + M[i, i]*W[i])/ M[i, i]

        if k in record:
            snaps[k] = W.copy()
        return W, snaps
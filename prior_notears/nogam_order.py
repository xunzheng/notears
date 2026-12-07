"""NoGAM leaf criterion with path-precedence constraints."""

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import cross_val_predict

from prior_notears.score_order import eligible_leaf_indices


def estimate_nogam_order(X, paths, eta=1e-3):
    """Use the DoDiscover NoGAM regression settings and restrict eligible leaves."""
    X = np.asarray(X, dtype=float)
    remaining = list(range(X.shape[1]))
    leaves = []
    folds = min(5, len(X))
    if folds < 2:
        raise ValueError("NoGAM requires at least two samples")

    while len(remaining) > 1:
        candidates = eligible_leaf_indices(remaining, paths)
        if len(candidates) == 1:
            leaves.append(remaining.pop(candidates[0]))
            continue

        data = X[:, remaining]
        distances = cdist(data, data, metric="sqeuclidean")
        nonzero = distances[distances > 0]
        bandwidth = np.median(np.sqrt(nonzero)) if nonzero.size else 1.0
        kernel = np.exp(-distances / (2 * bandwidth**2))
        gradient = (kernel @ data - kernel.sum(axis=1, keepdims=True) * data) / bandwidth**2
        # Multiplying the released (K / s + eta I) system by s.
        kernel.flat[::len(data) + 1] += eta * bandwidth
        score = solve(kernel, gradient[:, candidates], assume_a="pos")

        errors = []
        for col, index in enumerate(candidates):
            # The released DoDiscover implementation passes ridge_alpha as gamma.
            regressor = KernelRidge(kernel="rbf", alpha=0.01, gamma=0.01)
            predictors = np.delete(data, index, axis=1)
            residual = data[:, index] - cross_val_predict(regressor, predictors, data[:, index], cv=folds)
            fitted_score = cross_val_predict(regressor, residual[:, None], score[:, col], cv=folds)
            errors.append(np.mean((score[:, col] - fitted_score)**2))
        leaves.append(remaining.pop(candidates[int(np.argmin(errors))]))
    return remaining + leaves[::-1]

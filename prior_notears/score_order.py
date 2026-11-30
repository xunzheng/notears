"""Estimate and repair SCORE orders from saved nonlinear experiment data."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from prior_notears.linear_nocurl_joint_order_repair import potential_from_connectivity
from prior_notears.repair_nocurl_order import repair_p0


def _hessian_diagonal(X, eta):
    """RBF Stein estimator from Rolland et al. (2022), Equation 13."""
    distances_sq = cdist(X, X, metric="sqeuclidean")
    bandwidth_sq = float(np.median(np.sqrt(distances_sq)) ** 2)
    if bandwidth_sq == 0:
        positive_distances = distances_sq[distances_sq > 0]
        if positive_distances.size == 0:
            raise ValueError("SCORE cannot estimate an order from identical samples")
        bandwidth_sq = float(np.median(np.sqrt(positive_distances)) ** 2)

    kernel = np.exp(-distances_sq / (2.0 * bandwidth_sq))
    mass = kernel.sum(axis=1, keepdims=True)
    kernel_x = kernel @ X
    first_derivatives = (mass * X - kernel_x) / bandwidth_sq
    second_derivatives = (
        mass * X**2 - 2 * X * kernel_x + kernel @ (X**2)
    ) / bandwidth_sq**2 - mass / bandwidth_sq

    kernel.flat[::len(X) + 1] += eta
    factor = cho_factor(kernel, overwrite_a=True)
    score = cho_solve(factor, first_derivatives)
    return cho_solve(factor, second_derivatives) - score**2


def eligible_leaf_indices(active, paths):
    remaining = set(active)
    blocked = {source for source, target in paths if target in remaining}
    candidates = [index for index, node in enumerate(active) if node not in blocked]
    if not candidates:
        raise ValueError("Path priors imply a cyclic partial order")
    return candidates


def estimate_causal_order(X, eta=1e-3, *, paths=()):
    """Return the root-to-leaf order as zero-based data column indices."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("X_std must be a finite sample matrix with at least two rows")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite")

    remaining = list(range(X.shape[1]))
    reversed_order = []
    while len(remaining) > 1:
        diagonal = _hessian_diagonal(X[:, remaining], eta)
        variances = diagonal.var(axis=0)
        leaf_index = min(eligible_leaf_indices(remaining, paths), key=variances.__getitem__)
        reversed_order.append(remaining.pop(leaf_index))
    return remaining + reversed_order[::-1]


def estimate_repaired_order(experiment, eta=1e-3):
    """Use the saved standardized data and path priors without using B_true."""
    order = estimate_causal_order(experiment["X_std"], eta=eta)
    positions = np.argsort(order)
    connectivity = (positions[:, None] < positions[None, :]).astype(int)
    p0 = potential_from_connectivity(connectivity)
    priors = experiment["prior_knowledge_perfect_l2"]
    repaired = repair_p0(p0, priors.get("exist_path_pairs", []))
    return np.argsort(repaired, kind="stable").tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="+", type=Path, help="Existing experiment JSON file(s)")
    parser.add_argument("--eta", type=float, default=1e-3, help="Stein ridge regularization")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()

    if len(args.experiment) == 1:
        result = estimate_repaired_order(json.loads(args.experiment[0].read_text()), args.eta)
    else:
        result = {
            str(path): estimate_repaired_order(json.loads(path.read_text()), args.eta)
            for path in args.experiment
        }
    payload = json.dumps(result, indent=2)
    if args.output is None:
        print(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")


if __name__ == "__main__":
    main()

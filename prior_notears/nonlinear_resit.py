"""RESIT with prior knowledge on the nonlinear benchmark used by soft / NoCurl.

The data, ground truth and prior pairs come from
nonlinear_order_init.simulate_experiment, so every seed sees exactly the same
X_std and priors as nonlinear_order_init.py and nonlinear_nocurl.py.

Prior knowledge follows the lingam tutorial
(https://lingam.readthedocs.io/en/stable/tutorial/pk_resit.html):
make_prior_knowledge(paths=..., no_paths=...) and RESIT(regressor, prior_knowledge).
Note that RESIT uses path priors only as ordering constraints on the causal
order; it does not force the required paths to exist.
"""

import json
import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import lingam
from lingam.utils import make_prior_knowledge

from prior_notears import utils
from prior_notears.nonlinear_order_init import experiment_parser, simulate_experiment

# Prior types RESIT's prior matrix can express (as directed-path statements).
_PATH_KEYS = ("exist_path_pairs", "exist_edge_pairs")
_NO_PATH_KEYS = ("forbid_path_pairs",)


def resit_prior_matrix(priors, d):
    """Convert zero-based prior pairs to a lingam prior-knowledge matrix."""
    unsupported = [
        key for key, pairs in priors.items()
        if len(pairs) and key not in _PATH_KEYS + _NO_PATH_KEYS
    ]
    if unsupported:
        raise ValueError(f"RESIT prior knowledge cannot express: {unsupported}")
    paths = [tuple(map(int, pair)) for key in _PATH_KEYS for pair in priors.get(key, [])]
    no_paths = [tuple(map(int, pair)) for key in _NO_PATH_KEYS for pair in priors.get(key, [])]
    # make_prior_knowledge: (i, j) in paths means x_i has a directed path to
    # x_j, stored as matrix[j, i] = 1 (row = effect, column = cause).
    return make_prior_knowledge(
        n_variables=d, paths=paths or None, no_paths=no_paths or None,
    )


def fit_resit(X, prior_knowledge, *, seed, max_depth, n_estimators, alpha):
    """Fit RESIT and return B with B[i, j] = 1 meaning i -> j, plus the order."""
    regressor = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=1,
    )
    model = lingam.RESIT(
        regressor=regressor, random_state=seed,
        prior_knowledge=prior_knowledge, alpha=alpha,
    )
    model.fit(X)
    # lingam: adjacency_matrix_[i, j] != 0 means x_j -> x_i; transpose to the
    # NOTEARS convention used by B_true and count_accuracy.
    B_est = (np.asarray(model.adjacency_matrix_) != 0).astype(float).T
    return B_est, list(map(int, model.causal_order_))


def main():
    parser = experiment_parser(__doc__, lambda1_default=0.035)
    parser.add_argument("--alpha", type=float, default=0.01,
                        help="HSIC p-value threshold for RESIT edge pruning")
    parser.add_argument("--max_depth", type=int, default=4,
                        help="RandomForestRegressor max_depth (lingam tutorial: 4)")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--no_prior", action="store_true",
                        help="Also fit RESIT without prior knowledge")
    args = parser.parse_args()

    B_true, W_true, X, X_std, priors = simulate_experiment(args)
    d = args.num_nodes
    prior_matrix = resit_prior_matrix(priors, d)
    results = {
        "B_true": B_true.tolist(),
        "W_true": W_true.tolist(),
        "X": X.tolist(),
        "X_std": X_std.tolist(),
        "prior_knowledge_perfect_l2": priors,
        "resit_prior_knowledge_matrix": prior_matrix.tolist(),
        "method": "RESIT",
        "regressor": "RandomForestRegressor",
        "max_depth": args.max_depth,
        "n_estimators": args.n_estimators,
        "alpha": args.alpha,
        "evaluation_status": {},
    }

    conditions = [("prior_perfect_resit", prior_matrix)]
    if args.no_prior:
        conditions.insert(0, ("no_prior_resit", None))
    for label, pk in conditions:
        print(f">>> Evaluation [{label}] <<<", flush=True)
        start = time.perf_counter()
        B_est, order = fit_resit(
            X_std, pk, seed=args.seed, max_depth=args.max_depth,
            n_estimators=args.n_estimators, alpha=args.alpha,
        )
        results[f"running_time_{label}"] = time.perf_counter() - start
        results[f"W_est_{label}"] = B_est.tolist()
        results[f"causal_order_{label}"] = order
        satisfied, percentage = utils.evaluate_prior_knowledge(B_est, priors)
        results[f"satisfied_{label}"] = satisfied
        results[f"satisfied_percentage_{label}"] = percentage
        try:
            if not utils.is_dag(B_est):
                raise ValueError("Estimated graph contains a directed cycle")
            results[f"acc_{label}"] = utils.count_accuracy(B_true, B_est != 0)
        except Exception as exc:
            results["evaluation_status"][label] = {
                "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
            }
            print(f"Evaluation failed: {exc}", flush=True)
        else:
            results["evaluation_status"][label] = {"status": "completed"}
            acc = results[f"acc_{label}"]
            print(f"Result [{label}]: F1={acc['f1']:.4f} SHD={acc['shd']} "
                  f"satisfaction={percentage:.1f}% time={results[f'running_time_{label}']:.0f}s",
                  flush=True)

    output = args.output
    if output is None:
        from pathlib import Path
        output = (
            Path(__file__).resolve().parent.parent / f"nonlinear_resit_{args.prior_type}"
            / (f"nonlinear_resit_{args.prior_type}_{args.graph_type}{args.num_edges_per_node}_"
               f"d{d}_{args.sem_type}_n{args.num_samples}_rate{args.prior_rate}_seed{args.seed}_"
               f"alpha{args.alpha}_rf_depth{args.max_depth}.json")
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=4) + "\n")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

"""Fit NoCurl from a supplied or DirectLiNGAM order without repairing the initial potentials."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

import numpy as np

from prior_notears import utils
from prior_notears.direct_lingam_order import estimate_causal_order, fit_direct_lingam, simulate_experiment
from prior_notears.linear_nocurl_joint_order_repair import notears_linear as fit_from_connectivity
from prior_notears.linear_nocurl_joint_order_repair import result_filename


def connectivity_from_order(causal_order):
    """Build C[i, j] = 1 if i precedes j in the ordered column indices."""
    order = np.asarray(causal_order)
    if (
        order.ndim != 1
        or not np.issubdtype(order.dtype, np.integer)
        or order.size == 0
        or not np.array_equal(np.sort(order), np.arange(order.size))
    ):
        raise ValueError("causal_order must be a permutation of zero-based column indices")
    positions = np.empty(order.size, dtype=int)
    positions[order] = np.arange(order.size)
    return (positions[:, None] < positions[None, :]).astype(int)


def notears_linear(X, causal_order, lambda1, loss_type, tau, prior_knowledge=None, **solver_options):
    """Use the supplied order as the initial order for the shared NoCurl solver."""
    connectivity = connectivity_from_order(causal_order)
    return fit_from_connectivity(
        X, connectivity, lambda1, loss_type, tau, prior_knowledge,
        repair_order=False, **solver_options,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="JSON with X_std and optional NoCurl prior knowledge")
    parser.add_argument("--causal-order", type=Path, help="JSON array of zero-based column indices")
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-d", "--num_nodes", type=int, default=10)
    parser.add_argument("-e", "--num_edges_per_node", type=int, default=1)
    parser.add_argument("-g", "--graph_type", default="ER")
    parser.add_argument("-n", "--noise", default="gauss")
    parser.add_argument("-p", "--prior_type", choices=("exist_path_pairs", "forbid_path_pairs"),
                        default="exist_path_pairs")
    parser.add_argument("-r", "--prior_rate", type=float, default=0.25)
    parser.add_argument("--output", type=Path, help="Override the default result file")
    parser.add_argument("--lambda1", type=float, help="Defaults to the saved lambda1, or 0.1")
    parser.add_argument("--epsilon", type=float, help="Defaults to the saved initialization_epsilon, or 0.1")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--w_threshold", type=float, default=0.3)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if (args.data is None) != (args.causal_order is None):
        parser.error("--data and --causal-order must be supplied together")
    if not np.isfinite(args.prior_rate) or args.prior_rate < 0:
        parser.error("--prior_rate must be finite and nonnegative")

    if args.data is None:
        B_true, X_std = simulate_experiment(
            args.seed, args.num_nodes, args.num_edges_per_node, args.graph_type, args.noise,
        )
        priors = utils.generate_prior_knowledge(
            B_true, prior_type=args.prior_type, prior_rate=args.prior_rate,
            random_state=args.seed,
        )
        data = {}
    else:
        data = json.loads(args.data.read_text())
        X_std = data["X_std"]
        B_true = data.get("B_true")
        priors = data.get("prior_knowledge_perfect_l2")
        causal_order = json.loads(args.causal_order.read_text())
        no_prior_order = causal_order

    no_prior_order_time = prior_order_time = 0.0
    with redirect_stdout(sys.stderr):
        try:
            if args.data is None:
                start = time.perf_counter()
                no_prior_order = estimate_causal_order(X_std, args.seed)
                no_prior_order_time = time.perf_counter() - start
            print(">>> Evaluation [direct_lingam_with_prior] <<<", flush=True)
            start = time.perf_counter()
            lingam_model = fit_direct_lingam(np.asarray(X_std), args.seed, priors)
            lingam_order = [int(node) for node in lingam_model.causal_order_]
            lingam_time = time.perf_counter() - start
        except ModuleNotFoundError as exc:
            if exc.name != "lingam":
                raise
            parser.exit(1, "Install 'lingam' or use the admg environment for DirectLiNGAM.\n")
    if args.data is None:
        causal_order = lingam_order
        prior_order_time = lingam_time

    lambda1 = data.get("lambda1", 0.1) if args.lambda1 is None else args.lambda1
    epsilon = data.get("initialization_epsilon", 0.1) if args.epsilon is None else args.epsilon
    results = {
        "loss_type": "likelihood",
        "lambda1": lambda1,
        "epsilon": epsilon,
        "tau": args.tau,
        "prior_knowledge_perfect_l2": priors,
        "evaluation_status": {},
    }
    conditions = (
        ("no_prior_l2", "soft", no_prior_order, None, 0.0, no_prior_order_time),
        ("prior_perfect_l2_soft", "soft", causal_order, priors, args.tau, prior_order_time),
        ("prior_perfect_l2_hard", "hard", causal_order, priors, args.tau, prior_order_time),
    )
    with redirect_stdout(sys.stderr):
        for label, op, order, fitted_priors, tau, order_time in conditions:
            print(f">>> Evaluation [{label}] <<<", flush=True)
            start = time.perf_counter()
            W, success, p_init, p_final, W_unthresholded = notears_linear(
                X_std, order, lambda1, results["loss_type"], tau, prior_knowledge=fitted_priors,
                w_threshold=args.w_threshold, epsilon=epsilon, compare=args.compare,
                op=op, return_potentials=True, return_unthresholded=True,
            )
            # This call includes conversion from the order to p_init.
            nocurl_time = time.perf_counter() - start
            results[f"running_time_{label}"] = order_time + nocurl_time
            results[f"running_time_order_estimation_{label}"] = order_time
            results[f"running_time_nocurl_{label}"] = nocurl_time
            results[f"causal_order_{label}"] = order
            results[f"W_est_{label}"] = W.tolist()
            results[f"W_est_unthresholded_{label}"] = W_unthresholded.tolist()
            results[f"sol_success_{label}"] = bool(success)
            results[f"p_init_{label}"] = p_init.tolist()
            results[f"p_final_{label}"] = p_final.tolist()
            if priors:
                satisfied, percentage = utils.evaluate_prior_knowledge(W, priors)
                results[f"satisfied_{label}"] = satisfied
                results[f"satisfied_percentage_{label}"] = percentage
            if B_true is not None:
                results[f"acc_{label}"] = utils.count_accuracy(np.asarray(B_true), W != 0)
            results["evaluation_status"][label] = {"status": "completed"}

    label = "direct_lingam_with_prior"
    # LiNGAM stores [target, source], whereas this repository uses [source, target].
    W_lingam = lingam_model.adjacency_matrix_.T
    results[f"causal_order_{label}"] = lingam_order
    results[f"W_est_{label}"] = W_lingam.tolist()
    results[f"running_time_{label}"] = lingam_time
    if priors:
        satisfied, percentage = utils.evaluate_prior_knowledge(W_lingam, priors)
        results[f"satisfied_{label}"] = satisfied
        results[f"satisfied_percentage_{label}"] = percentage
    if B_true is not None:
        results[f"acc_{label}"] = utils.count_accuracy(np.asarray(B_true), W_lingam != 0)
    results["evaluation_status"][label] = {"status": "completed"}

    output_path = args.output
    if output_path is None and args.data is None:
        filename = result_filename(
            args.prior_type, args.graph_type, args.num_edges_per_node, args.num_nodes,
            args.noise, args.prior_rate, epsilon, args.seed, args.tau, lambda1, args.compare,
        )
        root = Path(__file__).resolve().parent.parent
        output_path = root / f"linear_nocurl_from_lingam_order_{args.prior_type}_likelihood" / filename

    if output_path is None:
        print(json.dumps(results))
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as file:
            json.dump(results, file, indent=4)
            file.write("\n")
        print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()

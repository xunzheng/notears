"""Estimate a causal order on the standardized NoCurl experiment data."""

import argparse
import json
import math

from sklearn.preprocessing import StandardScaler

from prior_notears import utils


def simulate_experiment(seed, num_nodes, num_edges_per_node, graph_type, noise):
    """Match the NoCurl CLI's simulation and RNG call order."""
    utils.set_random_seed(seed)
    B_true = utils.simulate_dag(num_nodes, num_edges_per_node * num_nodes, graph_type)
    W_true = utils.simulate_parameter(B_true)
    X = utils.simulate_linear_sem(W_true, 2000, noise)
    return B_true, StandardScaler().fit_transform(X)


def fit_direct_lingam(X_std, seed, priors=None):
    """Fit DirectLiNGAM with the experiment's path priors."""
    from lingam import DirectLiNGAM
    from lingam.utils import make_prior_knowledge

    prior_matrix = None
    if priors:
        prior_matrix = make_prior_knowledge(
            X_std.shape[1], paths=priors.get("exist_path_pairs"),
            no_paths=priors.get("forbid_path_pairs"),
        )
    # Strict reversal of sampled no-path pairs can create contradictory orders.
    model = DirectLiNGAM(
        random_state=seed, measure="pwling", prior_knowledge=prior_matrix,
        apply_prior_knowledge_softly=bool(priors and "forbid_path_pairs" in priors),
    )
    return model.fit(X_std)


def estimate_causal_order(X_std, seed, priors=None):
    """Return the fitted causal order as zero-based column indices."""
    model = fit_direct_lingam(X_std, seed, priors)
    return [int(node) for node in model.causal_order_]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-d", "--num_nodes", type=int, default=10)
    parser.add_argument("-e", "--num_edges_per_node", type=int, default=1)
    parser.add_argument("-g", "--graph_type", default="ER")
    parser.add_argument("-n", "--noise", default="gauss")
    parser.add_argument("-p", "--prior_type",
                        choices=("exist_path_pairs", "forbid_path_pairs"),
                        help="Path prior to sample. Omit for the no-prior fit.")
    parser.add_argument("-r", "--prior_rate", type=float, default=0.25)
    args = parser.parse_args()
    if not math.isfinite(args.prior_rate) or args.prior_rate < 0:
        parser.error("--prior_rate must be finite and nonnegative")

    B_true, X_std = simulate_experiment(
        args.seed, args.num_nodes, args.num_edges_per_node, args.graph_type, args.noise,
    )
    priors = None
    if args.prior_type:
        priors = utils.generate_prior_knowledge(
            B_true, prior_type=args.prior_type, prior_rate=args.prior_rate,
            random_state=args.seed,
        )
    try:
        causal_order = estimate_causal_order(X_std, args.seed, priors)
    except ModuleNotFoundError as exc:
        if exc.name != "lingam":
            raise
        parser.exit(1, "DirectLiNGAM requires the 'lingam' package. Install it with python -m pip install lingam.\n")
    print(json.dumps(causal_order))


if __name__ == "__main__":
    main()

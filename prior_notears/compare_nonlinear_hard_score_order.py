"""Compare paired nonlinear Hard, SCORE, TOPIC, NoGAM, and optional SciNO orders before and after repair."""

import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import networkx as nx
import numpy as np
import torch

from prior_notears import nonlinear_hard
from prior_notears.linear_nocurl_joint_order_repair import potential_from_connectivity
from prior_notears.nonlinear_order_init import experiment_parser, simulate_experiment
from prior_notears.repair_nocurl_order import repair_p0
from prior_notears.score_order import estimate_causal_order
from prior_notears.nogam_order import estimate_nogam_order
from prior_notears.topic_order import estimate_topic_order


METHODS = ("nonlinear_hard", "score", "topic", "nogam")


def order_result(potential, true_edges):
    source, target = true_edges
    forward = int(np.count_nonzero(potential[source] < potential[target]))
    tied = int(np.count_nonzero(potential[source] == potential[target]))
    total = len(source)
    return {
        "order": np.argsort(potential, kind="stable").tolist(),
        "potential": potential.tolist(),
        "true_edges_allowed": forward,
        "true_edges_tied": tied,
        "true_edges_total": total,
        "coverage": forward / total if total else None,
    }


def compare_seed(args, save):
    B_true, _, _, X_std, priors = simulate_experiment(args)
    paths = priors["exist_path_pairs"]
    true_edges = np.nonzero(B_true)
    d = X_std.shape[1]

    result = {"seed": args.seed, "exist_path_pairs": paths}

    def record(method, connectivity):
        before = potential_from_connectivity(connectivity)
        after = repair_p0(before, paths)
        result[method] = {
            "before_repair": order_result(before, true_edges),
            "after_repair": order_result(after, true_edges),
        }
        save(result)
        print(f"Saved {method} order for seed={args.seed}", flush=True)

    def connectivity(order):
        positions = np.argsort(order)
        return (positions[:, None] < positions[None, :]).astype(int)

    print("Fitting nonlinear Hard", flush=True)
    model = nonlinear_hard.NotearsMLP([d, 10, 1])
    weights = nonlinear_hard.notears_nonlinear(
        model, X_std, prior_knowledge=priors,
        lambda1=args.lambda1, lambda2=args.lambda2, w_threshold=args.w_threshold,
        epsilon=args.epsilon, compare=args.compare, max_iter=args.max_iter,
    )
    graph = nx.from_numpy_array(weights != 0, create_using=nx.DiGraph)
    closure = nx.transitive_closure(graph, reflexive=None)
    record("nonlinear_hard", nx.to_numpy_array(closure, nodelist=range(d), dtype=int))

    print("Estimating path-constrained SCORE order", flush=True)
    score_order = estimate_causal_order(X_std, eta=args.eta, paths=paths)
    record("score", connectivity(score_order))
    print("Estimating path-constrained TOPIC order", flush=True)
    record("topic", connectivity(estimate_topic_order(X_std, paths, root=args.topic_root, seed=args.seed)))
    print("Estimating path-constrained NoGAM order", flush=True)
    record("nogam", connectivity(estimate_nogam_order(X_std, paths, eta=args.eta)))
    if args.with_scino:
        from prior_notears.scino_order import estimate_scino_order

        print("Training SciNO and estimating its path-constrained order", flush=True)
        scino_order = estimate_scino_order(
            X_std, paths, root=args.scino_root, seed=args.seed,
            device=args.scino_device, epochs=args.scino_epochs,
            ordering_samples=args.scino_ordering_samples, eval_batch_size=args.scino_eval_batch_size,
        )
        record("scino", connectivity(scino_order))


def summarize(rows, methods):
    summary = {}
    for stage in ("before_repair", "after_repair"):
        scores = [
            {method: row.get(method, {}).get(stage, {}).get("coverage") for method in methods}
            for row in rows
        ]
        summary[stage] = {"valid_seeds": sum(all(v is not None for v in row.values()) for row in scores)}
        for method in methods:
            values = [row[method] for row in scores if row[method] is not None]
            summary[stage][f"{method}_mean_coverage"] = mean(values) if values else None
        for method in methods[1:]:
            pairs = [
                (row[method], row["nonlinear_hard"]) for row in scores
                if row[method] is not None and row["nonlinear_hard"] is not None
            ]
            summary[stage][f"{method}_vs_nonlinear_hard"] = {
                "wins": sum(score > hard for score, hard in pairs),
                "ties": sum(score == hard for score, hard in pairs),
                "losses": sum(score < hard for score, hard in pairs),
            }
    return summary


def save_progress(output, settings, row, methods):
    completed = [method for method in methods if method in row]
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                            prefix=f".{output.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({
                "settings": settings,
                "completed_methods": completed,
                "summary": summarize([row], methods),
                "results": [row],
            }, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = experiment_parser(__doc__)
    parser.set_defaults(seed=None, num_nodes=30, num_edges_per_node=2,
                        prior_type="exist_path_pairs", prior_rate=0.25, epsilon=0.05, sem_type="mim")
    parser.add_argument("--eta", type=float, default=1e-3)
    parser.add_argument("--max_iter", type=int, default=100)
    default_root = Path(__file__).resolve().parents[1] / "external" / "SciNO"
    parser.add_argument("--topic-root", type=Path,
                        default=default_root.parent / "causalchange")
    parser.add_argument("--with-scino", action="store_true", help="Also run SciNO")
    parser.add_argument("--scino-root", type=Path, default=default_root)
    parser.add_argument("--scino-device", default="cpu")
    parser.add_argument("--scino-epochs", type=int, default=2000)
    parser.add_argument("--scino-ordering-samples", type=int, default=1000)
    parser.add_argument("--scino-eval-batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.with_scino and min(args.scino_epochs, args.scino_ordering_samples, args.scino_eval_batch_size) < 1:
        parser.error("SciNO epochs, ordering samples and evaluation batch size must be positive")
    if args.prior_type != "exist_path_pairs":
        parser.error("This comparison uses exist_path_pairs")
    if not np.isfinite(args.prior_rate) or args.prior_rate < 0:
        parser.error("--prior_rate must be finite and nonnegative")
    if args.seed is None:
        parser.error("--seed is required")

    torch.set_default_dtype(torch.float64)
    print(f"Comparing orders for d={args.num_nodes}, seed={args.seed}", flush=True)

    settings = vars(args).copy()
    del settings["seed"], settings["output"], settings["tau"]
    settings["scino_root"] = str(args.scino_root)
    settings["topic_root"] = str(args.topic_root)
    methods = (*METHODS, "scino") if args.with_scino else METHODS
    prefix = "nonlinear_hard_vs_score_topic_nogam"
    if args.with_scino:
        prefix += "_scino"
    output = args.output or Path(f"{prefix}_order") / (
        f"{prefix}_{args.sem_type}_d{args.num_nodes}_rate{args.prior_rate}_seed{args.seed}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    compare_seed(args, lambda row: save_progress(output, settings, row, methods))
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

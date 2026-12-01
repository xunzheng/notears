"""Nonlinear NOTEARS with NoCurl potentials and structural priors."""

from functools import partial

import networkx as nx
import numpy as np
import torch
from scipy.special import expit

from notears.nonlinear import NotearsMLP, squared_loss
from prior_notears import linear_nocurl_joint_order_repair as linear_nocurl
from prior_notears import utils
from prior_notears.lbfgsb_scipy import LBFGSBScipy
from prior_notears.nonlinear_derivative import predict_and_derivative_adjacency
from prior_notears.nonlinear_order_init import fit_order_initialization
from prior_notears.repair_nocurl_order import repair_p0



def _gate_paths(W, w_thres, path_pairs, coefficient=None, gate_sharpness=100.0):
    """Length-neutral path strength R = (I - G)^{-1} - I.

    G_ij = (sigmoid(s (W_ij^2 - t^2)) - sigmoid(-s t^2)) / (1 - sigmoid(-s t^2))
    is a gate with G(0) = 0 and G(inf) = 1, so every edge counts as either
    "on" or "off" regardless of its magnitude. R_ij sums gate products over all
    i -> j paths without the 1/k! weights of expm, so a long chain of on-edges
    satisfies a constraint as easily as a direct shortcut. Under a fixed
    NoCurl order G is strictly triangular (nilpotent) and I - G is invertible.
    """
    W = np.asarray(W, dtype=float)
    if len(path_pairs) == 0:
        return np.empty(0) if coefficient is None else (np.empty(0), np.zeros(W.size))
    s = gate_sharpness
    mask = (W != 0).astype(float)
    sig = expit(s * (W * W - w_thres * w_thres))
    floor = expit(-s * w_thres * w_thres)
    scale = 1.0 / (1.0 - floor)
    G = mask * (sig - floor) * scale
    eye = np.eye(len(W))
    N = np.linalg.inv(eye - G)
    R = N - eye
    values = np.array([R[i, j] for i, j in path_pairs])
    if coefficient is None:
        return values
    C = np.zeros_like(W)
    for k, (i, j) in enumerate(path_pairs):
        C[i, j] += coefficient[k]
    grad_G = N.T @ C @ N.T
    grad_W = grad_G * mask * scale * s * sig * (1 - sig) * (2.0 * W)
    return values, grad_W.reshape(-1)


class _PriorConstraints:
    """Reuse the linear NoCurl residuals and weighted adjacency gradients."""

    def __init__(self, priors, threshold, epsilon, sharpness, compare,
                 path_measure="expm", gate_sharpness=100.0):
        self.threshold = threshold
        self.epsilon = epsilon
        equalities = [
            (linear_nocurl._forbid_edges, "forbid_edge_pairs"),
            (linear_nocurl._forbid_paths, "forbid_path_pairs"),
            (linear_nocurl._forbid_trek, "forbid_trek_pairs"),
        ]
        inequalities = [
            (linear_nocurl._exist_edges, "exist_edge_pairs"),
            (partial(linear_nocurl._exist_trek, sharpness=sharpness), "exist_trek_pairs"),
        ]
        if compare:
            equalities.append(
                (partial(linear_nocurl._exist_paths2, w_thres=threshold), "exist_path_pairs")
            )
        elif path_measure == "gate":
            inequalities.append(
                (partial(_gate_paths, gate_sharpness=gate_sharpness), "exist_path_pairs")
            )
        else:
            inequalities.append(
                (partial(linear_nocurl._exist_paths, sharpness=sharpness, nofloor=True), "exist_path_pairs")
            )
        self.equalities = [(fn, priors[key]) for fn, key in equalities if len(priors.get(key, []))]
        self.inequalities = [
            (fn, priors[key])
            for fn, key in inequalities if len(priors.get(key, []))
        ]

    def residuals(self, weights):
        equalities = [fn(weights, pairs) for fn, pairs in self.equalities]
        inequalities = [
            self.epsilon - fn(weights, self.threshold, pairs)
            for fn, pairs in self.inequalities
        ]
        return (
            np.concatenate(equalities) if equalities else np.empty(0),
            np.concatenate(inequalities) if inequalities else np.empty(0),
        )

    def gradient(self, weights, equality_coefficients, inequality_coefficients):
        gradient = np.zeros(weights.size)
        for terms, coefficients, args in (
            (self.equalities, equality_coefficients, ()),
            (self.inequalities, -inequality_coefficients, (self.threshold,)),
        ):
            offset = 0
            for fn, pairs in terms:
                end = offset + len(pairs)
                _, derivative = fn(weights, *args, pairs, coefficient=coefficients[offset:end])
                gradient += derivative
                offset = end
        return gradient.reshape(weights.shape)


def _break_potential_ties(potential, weights, decimals=9):
    """Order tied potentials by weighted in-degree minus out-degree.

    Potentials equal up to `decimals` are treated as one level. Inside a level,
    nodes with more incoming than outgoing weight in the unthresholded
    initialization move later (edges i -> j need p_j > p_i). The shift stays
    below half the smallest gap between levels, so levels never reorder.
    """
    base = np.round(np.asarray(potential, dtype=float), decimals)
    levels = np.unique(base)
    if levels.size == base.size:
        return base
    step = np.diff(levels).min() if levels.size > 1 else 1.0
    weights = np.abs(np.asarray(weights, dtype=float))
    score = weights.sum(axis=0) - weights.sum(axis=1)
    span = score.max() - score.min()
    score = (score - score.min()) / span if span > 0 else np.zeros_like(score)
    return base + 0.4 * step * score


def _rank_potentials(potential):
    """Return ranks 0..d-1 of the potentials, ties resolved by node index."""
    order = np.argsort(potential, kind="stable")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(len(order), dtype=float)
    return ranks


class _NoCurlMLP(NotearsMLP):
    """Optimize MLP first-layer weights directly under fixed order bounds."""

    def __init__(self, dims, bias, phi, weight_bound, initial_model):
        super().__init__(dims, bias=bias)
        self.register_buffer("fixed_phi", torch.as_tensor(phi), persistent=False)
        allowed = self.fixed_phi[:, None] > self.fixed_phi[None, :]
        mask = allowed[:, None, :].expand(-1, dims[1], -1).reshape_as(self.fc1_pos.weight)
        bounds = [(0, weight_bound) if allowed else (0, 0) for allowed in mask.flatten().tolist()]
        self.fc1_pos.weight.bounds = bounds
        self.fc1_neg.weight.bounds = bounds
        self.load_state_dict(initial_model.state_dict())
        with torch.no_grad():
            signed = self.fc1_pos.weight - self.fc1_neg.weight
            signed = signed.masked_fill(~mask, 0)
            if weight_bound is not None:
                signed = signed.clamp(-weight_bound, weight_bound)
            self.fc1_pos.weight.copy_(signed.clamp_min(0))
            self.fc1_neg.weight.copy_((-signed).clamp_min(0))


def _fit_nocurl(model, data, priors, *, op, tau, lambda1, lambda2,
                w_threshold, sharpness, epsilon, compare, max_iter, h_tol, rho_max,
                path_measure="expm", gate_sharpness=100.0):
    constraints = _PriorConstraints(priors, w_threshold, epsilon, sharpness, compare,
                                    path_measure, gate_sharpness)
    hard = op == "hard" and bool(constraints.equalities or constraints.inequalities)
    alpha = np.zeros(sum(len(pairs) for _, pairs in constraints.equalities))
    beta = np.zeros(sum(len(pairs) for _, pairs in constraints.inequalities))
    rho_e = rho_i = 1.0
    optimizer = LBFGSBScipy(model.parameters())

    def closure():
        optimizer.zero_grad()
        output, adjacency, derivative_l1 = predict_and_derivative_adjacency(
            model, data, return_derivative_l1=True
        )
        primal = squared_loss(output, data) + lambda1 * derivative_l1 + 0.5 * lambda2 * model.l2_reg()
        weights = adjacency.detach().numpy().astype(float, copy=False)
        c_e, c_i = constraints.residuals(weights)
        if hard:
            positive = np.maximum(beta + rho_i * c_i, 0.0)
            penalty = alpha @ c_e + 0.5 * rho_e * (c_e @ c_e)
            penalty += ((positive - beta) @ (positive + beta)) / (2 * rho_i)
            coeff_e = alpha + rho_e * c_e
            coeff_i = positive
        else:
            penalty = tau * (c_e.sum() + np.maximum(c_i, 0.0).sum())
            coeff_e = np.full_like(c_e, tau)
            coeff_i = tau * (c_i > 0)
        grad = constraints.gradient(weights, coeff_e, coeff_i)
        objective = primal + primal.new_tensor(penalty)
        if not torch.isfinite(objective) or not np.isfinite(grad).all():
            raise FloatingPointError("Non-finite NoCurl objective or prior gradient")
        torch.autograd.backward(
            (primal, adjacency), (torch.ones_like(primal), adjacency.new_tensor(grad))
        )
        return objective

    @torch.no_grad()
    def adjacency_matrix():
        return predict_and_derivative_adjacency(model, data)[1].numpy()

    if not hard:
        solution = optimizer.step(closure, finite_retry=True)
        return adjacency_matrix(), bool(solution.success)

    previous_e = previous_i = np.inf
    converged = False
    for _ in range(max_iter):
        while True:
            solution = optimizer.step(closure, finite_retry=True)
            c_e, c_i = constraints.residuals(adjacency_matrix())
            abs_e = np.abs(c_e)
            positive_i = np.maximum(c_i, 0.0)
            norm_e, norm_i = np.linalg.norm(abs_e), np.linalg.norm(positive_i)
            max_e, max_i = abs_e.max(initial=0.0), positive_i.max(initial=0.0)
            increase_e = max_e > h_tol and norm_e > 0.25 * previous_e and rho_e < rho_max
            increase_i = max_i > h_tol and norm_i > 0.25 * previous_i and rho_i < rho_max
            if not (increase_e or increase_i):
                break
            if increase_e:
                rho_e = min(10 * rho_e, rho_max)
            if increase_i:
                rho_i = min(10 * rho_i, rho_max)
        if max(max_e, max_i) <= h_tol:
            converged = bool(solution.success)
            break
        previous_e, previous_i = norm_e, norm_i
        alpha += rho_e * c_e
        beta = np.maximum(beta + rho_i * c_i, 0.0)
    return adjacency_matrix(), converged


def notears_nonlinear(
    X, prior_knowledge=None, *, w_threshold=0.3, dims=None, bias=True, op="hard",
    lambda1=0.035, lambda2=0.01, tau=1.0,
    sharpness=50.0, epsilon=0.1, compare=False,
    path_measure="expm", gate_sharpness=100.0,
    max_iter=100, h_tol=1e-8, rho_max=1e16, weight_bound=None,
    return_initialization=False,
):
    """Fit an order-guided MLP, repair its potential, then refit with NoCurl."""
    data = torch.as_tensor(X, dtype=torch.get_default_dtype(), device="cpu")
    if data.ndim != 2 or min(data.shape) < 1 or not torch.isfinite(data).all():
        raise ValueError("X must be a finite, nonempty sample-by-node matrix")
    if op not in ("soft", "hard"):
        raise ValueError("op must be 'soft' or 'hard'")
    if path_measure not in ("expm", "gate"):
        raise ValueError("path_measure must be 'expm' or 'gate'")
    if not np.isfinite(w_threshold) or w_threshold < 0:
        raise ValueError("The derivative threshold must be finite and nonnegative")
    if max_iter < 1 or not np.isfinite(h_tol) or h_tol < 0 or not np.isfinite(rho_max) or rho_max < 1:
        raise ValueError("Invalid iteration limit, feasibility tolerance, or rho limit")
    if weight_bound is not None and (not np.isfinite(weight_bound) or weight_bound <= 0):
        raise ValueError("weight_bound must be positive and finite")
    d = data.shape[1]
    dims = [d, 10, 1] if dims is None else dims
    if len(dims) < 2 or dims[0] != d or dims[-1] != 1 or any(width < 1 for width in dims):
        raise ValueError("dims must start with the number of nodes and end in 1")
    priors = {} if prior_knowledge is None else prior_knowledge

    exist_paths = priors.get("exist_path_pairs", [])
    initial_model = NotearsMLP(dims, bias=bias)
    W_init_raw, init_success = fit_order_initialization(
        initial_model, data, exist_paths,
        lambda1=lambda1, lambda2=lambda2, max_iter=max_iter,
        h_tol=h_tol, rho_max=rho_max, fit_without_paths=True,
    )
    W_init = np.where(W_init_raw >= w_threshold, W_init_raw, 0.0)
    graph = nx.from_numpy_array(W_init != 0, create_using=nx.DiGraph)
    closure = nx.transitive_closure(graph, reflexive=None)
    reachability = nx.to_numpy_array(closure, nodelist=range(d), dtype=int)
    p_original = linear_nocurl.potential_from_connectivity(reachability)
    # Thresholded reachability gives the primary order; the unthresholded
    # initialization only orders nodes whose potentials tie.
    p_tiebroken = _break_potential_ties(p_original, W_init_raw)
    required_order = [*priors.get("exist_edge_pairs", []), *exist_paths]
    p_repaired = repair_p0(p_tiebroken, required_order)
    # Only the order of p is used, so encode it as ranks 0..d-1: every
    # allowed direction then has a unit gap instead of a floating-point one.
    p_init = _rank_potentials(p_repaired)

    model = _NoCurlMLP(dims, bias, p_init, weight_bound, initial_model)
    unthresholded, success = _fit_nocurl(
        model, data, priors, op=op, tau=tau, lambda1=lambda1, lambda2=lambda2,
        w_threshold=w_threshold, sharpness=sharpness, epsilon=epsilon,
        compare=compare, max_iter=max_iter, h_tol=h_tol, rho_max=rho_max,
        path_measure=path_measure, gate_sharpness=gate_sharpness,
    )
    weights = unthresholded.copy()
    weights[weights < w_threshold] = 0
    if op == "hard" and any(len(pairs) for pairs in priors.values()):
        satisfied, _ = utils.evaluate_prior_knowledge(weights, priors)
        success = success and satisfied == sum(len(pairs) for pairs in priors.values())
    if return_initialization:
        constraints = _PriorConstraints(priors, w_threshold, epsilon, sharpness, compare,
                                        path_measure, gate_sharpness)
        c_e, c_i = constraints.residuals(unthresholded)
        return weights, success, {
            "W_init": W_init,
            "W_init_unthresholded": W_init_raw,
            "W_init_success": np.asarray(init_success),
            "reachability_matrix": reachability,
            "p_init_original": p_original,
            "p_init_tiebroken": p_tiebroken,
            "p_init_repaired": p_repaired,
            "p_init": model.fixed_phi.numpy().copy(),
            "p_final": model.fixed_phi.numpy().copy(),
            "W_est_unthresholded": unthresholded,
            "equality_constraint_residuals": c_e,
            "inequality_constraint_residuals": c_i,
            "continuous_priors_satisfied": np.asarray(
                np.count_nonzero(np.abs(c_e) <= h_tol) + np.count_nonzero(c_i <= h_tol)
            ),
            "continuous_priors_total": np.asarray(c_e.size + c_i.size),
        }
    return weights, success


def main():
    import json
    from pathlib import Path
    import time

    from prior_notears.nonlinear_order_init import experiment_parser, simulate_experiment

    parser = experiment_parser(__doc__, lambda1_default=0.035)
    parser.add_argument("--op", choices=("soft", "hard"), default="hard")
    parser.add_argument("--path_measure", choices=("expm", "gate"), default="expm",
                        help="exist-path strength: expm(softplus) or gated (I-G)^-1 - I")
    parser.add_argument("--gate_sharpness", type=float, default=100.0)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    B_true, W_true, X, X_std, priors = simulate_experiment(args)

    start = time.perf_counter()
    weights, success, initialization = notears_nonlinear(
        X_std, priors, op=args.op, lambda1=args.lambda1, lambda2=args.lambda2,
        tau=args.tau, epsilon=args.epsilon, w_threshold=args.w_threshold,
        compare=args.compare, path_measure=args.path_measure,
        gate_sharpness=args.gate_sharpness, return_initialization=True,
    )
    elapsed = time.perf_counter() - start
    satisfied, percentage = utils.evaluate_prior_knowledge(weights, priors)
    label = f"prior_perfect_l2_{args.op}"
    results = {
        "B_true": B_true.tolist(),
        "W_true": W_true.tolist(),
        "X": X.tolist(),
        "X_std": X_std.tolist(),
        "prior_knowledge_perfect_l2": priors,
        "loss_type": args.loss_type,
        "lambda1": args.lambda1,
        "sparsity_regularizer": "mean_absolute_input_derivative",
        "lambda2": args.lambda2,
        "tau": args.tau,
        "epsilon": args.epsilon,
        "compare": args.compare,
        "path_measure": args.path_measure,
        "gate_sharpness": args.gate_sharpness,
        "edge_strength": "rms_input_derivative",
        "w_threshold": args.w_threshold,
        "first_layer_initialization": "order_init_projected_weights",
        "order_initialization": "nonlinear_order_init",
        "potential_optimization": "fixed",
        f"W_est_{label}": weights.tolist(),
        f"sol_success_{label}": success,
        f"running_time_{label}": elapsed,
        f"satisfied_{label}": satisfied,
        f"satisfied_percentage_{label}": percentage,
        f"acc_{label}": utils.count_accuracy(B_true, weights != 0),
    }
    results.update({key: array.tolist() for key, array in initialization.items()})

    output = args.output
    if output is None:
        mode = f"{args.op}_compare" if args.compare else args.op
        filename = (
            f"nonlinear_nocurl_{args.prior_type}_{args.graph_type}{args.num_edges_per_node}_"
            f"d{args.num_nodes}_{args.sem_type}_n{args.num_samples}_rate{args.prior_rate}_"
            f"epsilon{args.epsilon}_seed{args.seed}_tau{args.tau}_{mode}_"
            f"derivative_threshold{args.w_threshold}_l2_unit_noise_lambda1{args.lambda1}_lambda2{args.lambda2}_mlp_derivative_order_init_fixed_p.json"
        )
        root = Path(__file__).resolve().parent.parent
        output = root / f"nonlinear_nocurl_{args.prior_type}" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=4) + "\n")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

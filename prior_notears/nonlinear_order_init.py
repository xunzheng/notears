"""Order-guided Soft NOTEARS for the nonlinear MLP."""

import fcntl
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

from notears.nonlinear import NotearsMLP, squared_loss
from prior_notears import linear_order_init as linear
from prior_notears.lbfgsb_scipy import LBFGSBScipy
from prior_notears import nonlinear_derivative
from prior_notears.nonlinear_derivative import (
    SPARSITY_PENALTIES,
    predict_and_derivative_adjacency,
    sparsity_penalty,
)


def nv_loglik_loss(output, target):
    """Gaussian negative log-likelihood with one noise variance per node.

    For node j with residuals r_nj, minimizing
    (n/2) log(2 pi s_j^2) + sum_n r_nj^2 / (2 s_j^2) over s_j^2 gives
    s_j^2 = MSE_j; substituting back and dropping constants, then dividing
    by n, leaves 0.5 * sum_j log MSE_j (profile likelihood, GOLEM-NV style).
    Unlike the squared loss it does not assume equal noise variances, which
    standardized data violates. The log|det| Jacobian term is 0 on a DAG.
    """
    n = target.shape[0]
    mse_per_node = ((output - target) ** 2).sum(dim=0) / n
    return 0.5 * torch.log(mse_per_node).sum()


DATA_LOSSES = {"l2": squared_loss, "nv": nv_loglik_loss}


def data_loss_for(loss_type):
    """Return the data-fit term for a loss_type name ('l2' or 'nv')."""
    try:
        return DATA_LOSSES[loss_type]
    except KeyError:
        raise ValueError(f"loss_type must be one of {sorted(DATA_LOSSES)}") from None


def _soft_prior_terms(priors, w_threshold, sharpness, compare):
    forbid = (
        ("forbid_edge_pairs", linear._forbid_edges),
        ("forbid_path_pairs", linear._forbid_paths),
        ("forbid_trek_pairs", linear._forbid_trek),
    )
    exist = (
        ("exist_edge_pairs", linear._exist_edges),
        ("exist_path_pairs", partial(linear._exist_paths, sharpness=sharpness, nofloor=True)),
        ("exist_trek_pairs", partial(linear._exist_trek, sharpness=sharpness)),
    )
    equalities = [(fn, priors[key]) for key, fn in forbid if len(priors.get(key, []))]
    inequalities = [
        (fn, priors[key]) for key, fn in exist
        if len(priors.get(key, [])) and (not compare or key != "exist_path_pairs")
    ]
    compare_paths = priors.get("exist_path_pairs", []) if compare else []

    def evaluate(weights, epsilon):
        value = 0.0
        gradient = np.zeros(weights.size)
        for fn, pairs in equalities:
            terms, derivative = fn(weights, pairs, coefficient=np.ones(len(pairs)))
            value += terms.sum()
            gradient += derivative
        for fn, pairs in inequalities:
            residual = epsilon - fn(weights, w_threshold, pairs)
            value += np.maximum(residual, 0.0).sum()
            _, derivative = fn(weights, w_threshold, pairs, coefficient=-(residual > 0).astype(float))
            gradient += derivative
        if len(compare_paths):
            term, derivative = linear._exist_paths2(weights, w_threshold, compare_paths)
            value += term
            gradient += derivative
        return value, gradient.reshape(weights.shape)

    return evaluate


def _reverse_path_term(weights, reverse_mask):
    if reverse_mask is None:
        return 0.0, np.zeros_like(weights)
    squared = weights**2
    value = scipy.linalg.expm(squared)[reverse_mask].sum()
    derivative = scipy.linalg.expm_frechet(
        squared.T, reverse_mask.astype(weights.dtype), compute_expm=False
    )
    return value, 2 * weights * derivative


def _fit(model, data, *, data_loss, lambda1, lambda2, tau, priors, w_threshold,
         sharpness, epsilon, compare, max_iter, h_tol, rho_max, reverse_mask=None,
         penalty="l1", mcp_delta=0.2):
    prior = _soft_prior_terms(priors, w_threshold, sharpness, compare)
    optimizer = LBFGSBScipy(model.parameters())
    rho, alpha, previous_h = 1.0, 0.0, np.inf

    def closure():
        optimizer.zero_grad()
        prediction, adjacency, derivative_l1 = predict_and_derivative_adjacency(
            model, data, return_derivative_l1=True
        )
        weights = adjacency.detach().numpy().astype(float, copy=False)
        structural_h, structural_grad = linear._h(weights)
        reverse_value, reverse_grad = _reverse_path_term(weights, reverse_mask)
        h = structural_h + reverse_value
        prior_value, prior_gradient = prior(weights, epsilon)
        primal = (
            data_loss(prediction, data)
            + sparsity_penalty(adjacency, derivative_l1, penalty=penalty,
                               lambda1=lambda1, mcp_delta=mcp_delta)
            + 0.5 * lambda2 * model.l2_reg()
        )
        al_term = alpha * h + 0.5 * rho * h**2 + tau * prior_value
        objective = primal + primal.new_tensor(al_term)
        multiplier = alpha + rho * h
        gradient = multiplier * (structural_grad + reverse_grad) + tau * prior_gradient
        if not torch.isfinite(objective) or not np.isfinite(gradient).all():
            raise FloatingPointError("Non-finite augmented objective or graph gradient")
        torch.autograd.backward(
            (primal, adjacency),
            (torch.ones_like(primal), adjacency.new_tensor(gradient)),
        )
        return objective

    for _ in range(max_iter):
        while True:
            solution = optimizer.step(closure, finite_retry=True)
            with torch.no_grad():
                weights = predict_and_derivative_adjacency(model, data)[1].numpy()
                reverse_value, _ = _reverse_path_term(weights.astype(float, copy=False), reverse_mask)
                h = linear._h(weights)[0] + reverse_value
            if not np.isfinite(h):
                raise FloatingPointError("Non-finite acyclicity after L-BFGS-B")
            if h <= 0.25 * previous_h or rho >= rho_max:
                break
            rho = min(10 * rho, rho_max)
            if rho >= rho_max:
                break
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
        previous_h = h
    return weights, bool(solution.success and h <= h_tol)


@torch.no_grad()
def reinitialize_nodes(model, nodes, *, seed=0, fc1_mask=None):
    """Give the MLPs of `nodes` a fresh default NOTEARS-MLP initialization.

    A node whose first- and second-layer weights are both ~0 sits at the
    saddle of its two-layer MLP: all of its input derivatives, and therefore
    the gradient of every exist-path term ending at it, are ~0. Only the
    parameters belonging to `nodes` change. `fc1_mask` (shape of fc1 weights)
    marks the allowed first-layer entries; by default every entry except the
    self-loop. Shared by Soft and NoCurl so both reset nodes identically.
    """
    nodes = [int(j) for j in nodes]
    if not nodes:
        return
    d, m1 = model.dims[0], model.dims[1]
    if fc1_mask is None:
        rows = torch.arange(d * m1) // m1
        fc1_mask = rows[:, None] != torch.arange(d)[None, :]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fresh = NotearsMLP(model.dims, bias=model.fc1_pos.bias is not None)
    signed = model.fc1_pos.weight - model.fc1_neg.weight
    fresh_signed = fresh.fc1_pos.weight - fresh.fc1_neg.weight
    for j in nodes:
        rows = slice(j * m1, (j + 1) * m1)
        signed[rows] = fresh_signed[rows]
        if model.fc1_pos.bias is not None:
            model.fc1_pos.bias[rows] = fresh.fc1_pos.bias[rows]
            model.fc1_neg.bias[rows] = fresh.fc1_neg.bias[rows]
        for layer, fresh_layer in zip(model.fc2, fresh.fc2):
            layer.weight[j] = fresh_layer.weight[j]
            if layer.bias is not None:
                layer.bias[j] = fresh_layer.bias[j]
    signed = signed.masked_fill(~fc1_mask, 0)
    model.fc1_pos.weight.copy_(signed.clamp_min(0))
    model.fc1_neg.weight.copy_((-signed).clamp_min(0))


def dead_prior_targets(model, data, priors, revive_tol):
    """Targets of exist-path/edge priors whose max incoming strength < revive_tol."""
    targets = sorted({
        int(j) for key in ("exist_edge_pairs", "exist_path_pairs")
        for _, j in priors.get(key, [])
    })
    with torch.no_grad():
        weights = predict_and_derivative_adjacency(model, data)[1].numpy()
    return [j for j in targets if weights[:, j].max(initial=0.0) < revive_tol]


INIT_CACHE_DIR = Path(
    os.environ.get(
        "ORDER_INIT_CACHE_DIR",
        Path(__file__).resolve().parent.parent / "order_init_cache",
    )
)


def _init_cache_key(model, data, exist_paths, settings):
    """Hash every input that determines the order-guided initialization."""
    digest = hashlib.sha256()
    digest.update(data.detach().cpu().numpy().astype(np.float64).tobytes())
    digest.update(json.dumps(sorted(map(list, exist_paths))).encode())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().astype(np.float64).tobytes())
    return digest.hexdigest()


def fit_order_initialization(
    model, data, exist_paths, *, lambda1, lambda2, max_iter, h_tol, rho_max,
    fit_without_paths=False, loss_type="l2", penalty="l1", mcp_delta=0.2,
):
    """Fit the unpruned NOTEARS MLP with the reverse-path mask.

    Soft (order_init) and NoCurl share this initialization. Results are cached
    on disk, keyed by a hash of the data, priors, settings and initial model
    parameters, so each seed is fitted once. A file lock lets concurrent runs
    of the same seed wait for the first one instead of fitting twice.
    """
    data = data - data.mean(dim=0)
    if not len(exist_paths) and not fit_without_paths:
        with torch.no_grad():
            return predict_and_derivative_adjacency(model, data)[1].numpy(), True
    settings = dict(lambda1=lambda1, lambda2=lambda2, max_iter=max_iter,
                    h_tol=h_tol, rho_max=rho_max,
                    derivative_samples=nonlinear_derivative.DERIVATIVE_SAMPLES)
    if loss_type != "l2":
        # Only non-default losses enter the key, so existing L2 caches stay valid.
        settings["loss_type"] = loss_type
    if penalty != "l1":
        settings.update(penalty=penalty, mcp_delta=mcp_delta)
    key = _init_cache_key(model, data, exist_paths, settings)
    INIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = INIT_CACHE_DIR / f"{key}.pt"
    with open(INIT_CACHE_DIR / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_file.exists():
            cached = torch.load(cache_file, weights_only=False)
            model.load_state_dict(cached["state_dict"])
            print(f"Loaded cached order initialization {cache_file.name}", flush=True)
            return cached["W_init"], cached["success"]
        reverse_mask = linear._reverse_order_mask(data.shape[1], exist_paths) if len(exist_paths) else None
        W_init, success = _fit(
            model, data, data_loss=data_loss_for(loss_type),
            lambda1=lambda1, lambda2=lambda2, tau=0.0, priors={},
            w_threshold=0.0, sharpness=50.0, epsilon=0.1, compare=False,
            max_iter=max_iter, h_tol=h_tol, rho_max=rho_max, reverse_mask=reverse_mask,
            penalty=penalty, mcp_delta=mcp_delta,
        )
        temporary = cache_file.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "W_init": W_init, "success": success}, temporary)
        temporary.replace(cache_file)
        return W_init, success


def notears_nonlinear(
    model: NotearsMLP,
    X,
    prior_knowledge=None,
    *,
    lambda1=0.035,
    lambda2=0.01,
    tau=1.0,
    max_iter=100,
    h_tol=1e-8,
    rho_max=1e16,
    w_threshold=0.3,
    sharpness=50.0,
    epsilon=0.1,
    compare=False,
    return_initialization=False,
    return_unthresholded=False,
    revive_dead_targets=False,
    revive_tol=1e-3,
    revive_info=None,
    loss_type="l2",
    penalty="l1",
    mcp_delta=0.2,
):
    """Fit Soft NOTEARS in place, optionally warm-started by an order-guided fit.

    With revive_dead_targets, prior targets whose MLP collapsed in the shared
    initialization are re-initialized once before the soft fit. This matches
    NoCurl hard's rule of one restart per node per penalty level: Soft has a
    single, fixed penalty level (tau), so it gets the pre-fit restart only.
    """
    parameter = next(model.parameters())
    if parameter.device.type != "cpu" or parameter.dtype != torch.get_default_dtype():
        raise ValueError("Use a CPU model with the current PyTorch default dtype")
    data = torch.as_tensor(X, dtype=parameter.dtype, device=parameter.device)
    if data.ndim != 2 or not data.shape[0] or data.shape[1] != model.dims[0]:
        raise ValueError("X must have samples and one column per model node")
    if not torch.isfinite(data).all():
        raise ValueError("X must be finite")
    if max_iter < 1 or not np.isfinite(rho_max) or rho_max < 1:
        raise ValueError("Invalid iteration or penalty limit")
    for name, value in {
        "lambda1": lambda1, "lambda2": lambda2, "tau": tau,
        "h_tol": h_tol, "w_threshold": w_threshold,
    }.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    priors = {} if prior_knowledge is None else prior_knowledge
    options = dict(
        data_loss=data_loss_for(loss_type), lambda1=lambda1, lambda2=lambda2,
        w_threshold=w_threshold, sharpness=sharpness, epsilon=epsilon,
        compare=compare, max_iter=max_iter, h_tol=h_tol, rho_max=rho_max,
        penalty=penalty, mcp_delta=mcp_delta,
    )
    paths = priors.get("exist_path_pairs", [])
    W_init, init_success = fit_order_initialization(
        model, data, paths, lambda1=lambda1, lambda2=lambda2, max_iter=max_iter,
        h_tol=h_tol, rho_max=rho_max, loss_type=loss_type,
        penalty=penalty, mcp_delta=mcp_delta,
    )
    centered = data - data.mean(dim=0)
    dead = dead_prior_targets(model, centered, priors, revive_tol)
    revived = dead if revive_dead_targets else []
    reinitialize_nodes(model, revived)
    if dead:
        print(f"Dead prior targets (max incoming strength < {revive_tol}): {dead}; "
              f"{'revived' if revived else 'not revived'}", flush=True)
    if revive_info is not None:
        revive_info.update(dead_prior_targets=dead, revived_prior_targets=revived)
    weights, success = _fit(model, centered, tau=tau, priors=priors, **options)
    unthresholded = weights.copy() if return_unthresholded else None
    weights[weights < w_threshold] = 0
    result = (weights, success)
    if return_initialization:
        result += (W_init, init_success)
    if return_unthresholded:
        result += (unthresholded,)
    return result


def experiment_parser(description, *, lambda1_default=0.01):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-d", "--num_nodes", type=int, default=10)
    parser.add_argument("-e", "--num_edges_per_node", type=int, default=1)
    parser.add_argument("-g", "--graph_type", default="ER")
    parser.add_argument("-l", "--loss_type", choices=tuple(DATA_LOSSES), default="l2",
                        help="data fit: l2 (squared loss) or nv (per-node Gaussian NLL)")
    parser.add_argument("-m", "--sem_type", choices=("mlp", "mim", "gp", "gp-add"), default="gp")
    parser.add_argument("-p", "--prior_type", default="mix")
    parser.add_argument("-r", "--prior_rate", type=float, default=0.25)
    parser.add_argument("-t", "--w_threshold", type=float, default=0.3)
    parser.add_argument("-ep", "--epsilon", type=float, default=0.1)
    parser.add_argument("-c", "--compare", action="store_true")
    parser.add_argument("-tau", "--tau", type=float, default=1.0)
    parser.add_argument("--lambda1", type=float, default=lambda1_default)
    parser.add_argument("--lambda2", type=float, default=0.01)
    parser.add_argument("--penalty", choices=SPARSITY_PENALTIES, default="l1",
                        help="sparsity: l1 (mean |derivative|) or mcp (quasi-MCP on RMS edge strength)")
    parser.add_argument("--mcp_delta", type=float, default=0.2,
                        help="quasi-MCP delta; edges with RMS strength >= delta are not shrunk")
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    return parser


HELDOUT_FRACTION = 0.2


def heldout_split(num_samples, seed, fraction=HELDOUT_FRACTION):
    """Seeded train / held-out sample indices for selecting lambda."""
    order = np.random.default_rng(seed).permutation(num_samples)
    num_test = int(round(fraction * num_samples))
    return np.sort(order[num_test:]), np.sort(order[:num_test])


def gaussian_nll(model, train, test):
    """Per-sample Gaussian NLL of an MLP SEM (up to the constant d/2 log 2 pi).

    Noise variances are estimated on the training split and the test split is
    centered with the training mean, so nothing about the test split leaks in.
    Returns the predictive NLL on test, the profile NLL 1/2 sum_j log MSE_j on
    test (same formula as the nv training loss), and the per-node test MSEs.
    """
    mean = train.mean(dim=0)
    train, test = train - mean, test - mean
    with torch.no_grad():
        variance = ((model(train) - train) ** 2).mean(dim=0)
        test_mse = ((model(test) - test) ** 2).mean(dim=0)
    predictive = 0.5 * (torch.log(variance) + test_mse / variance).sum()
    profile = 0.5 * torch.log(test_mse).sum()
    return predictive.item(), profile.item(), test_mse.tolist()


def penalty_tag(args):
    """Filename suffix for non-default sparsity penalties (empty for L1)."""
    return "" if args.penalty == "l1" else f"_mcp_delta{args.mcp_delta}"


def simulate_experiment(args):
    from sklearn.preprocessing import StandardScaler

    from prior_notears import utils

    utils.set_random_seed(args.seed)
    d = args.num_nodes
    B_true = utils.simulate_dag(d, args.num_edges_per_node * d, args.graph_type)
    X, W_true = utils.simulate_nonlinear_sem(
        B_true, args.num_samples, args.sem_type, return_weighted_adjacency=True
    )
    X_std = StandardScaler().fit_transform(X)
    priors = utils.generate_prior_knowledge(
        B_true, prior_rate=args.prior_rate, prior_type=args.prior_type, random_state=args.seed
    )
    return B_true, W_true, X, X_std, priors


def main():
    import json
    from pathlib import Path
    import time

    from Varsortability.src.varsortability import varsortability

    from prior_notears import utils

    parser = experiment_parser(__doc__, lambda1_default=0.035)
    parser.add_argument("--revive_dead_targets", action="store_true",
                        help="re-initialize prior targets whose MLP collapsed, once before the soft fit")
    parser.add_argument("--revive_tol", type=float, default=1e-3)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    B_true, W_true, X, X_std, priors = simulate_experiment(args)
    d = args.num_nodes
    results = {
        "B_true": B_true.tolist(),
        "W_true": W_true.tolist(),
        "X": X.tolist(),
        "X_std": X_std.tolist(),
        "varsortability_score": float(varsortability(X_std, B_true)),
        "prior_knowledge_perfect_l2": priors,
        "evaluation_status": {},
        "lambda1": args.lambda1,
        "sparsity_regularizer": ("mean_absolute_input_derivative" if args.penalty == "l1"
                                 else "quasi_mcp_rms_input_derivative"),
        "penalty": args.penalty,
        "mcp_delta": args.mcp_delta,
        "lambda2": args.lambda2,
        "tau": args.tau,
        "epsilon": args.epsilon,
        "compare": args.compare,
        "loss_type": args.loss_type,
        "edge_strength": "rms_input_derivative",
        "w_threshold": args.w_threshold,
        "revive_dead_targets": args.revive_dead_targets,
        "revive_tol": args.revive_tol,
    }
    for label, with_prior in (
        # The no-prior fit uses only the training split; its held-out NLL is
        # the prior-free criterion for choosing lambda (shared by soft and hard).
        ("no_prior_l2", False),
        ("prior_perfect_l2", True),
    ):
        print(f">>> Evaluation [{label}] <<<", flush=True)
        torch.manual_seed(args.seed)
        model = NotearsMLP([d, 10, 1])
        start = time.perf_counter()
        revive_info = {}
        if with_prior:
            weights, success, W_init, init_success, unthresholded = notears_nonlinear(
                model, X_std, priors, lambda1=args.lambda1, lambda2=args.lambda2,
                tau=args.tau, w_threshold=args.w_threshold, epsilon=args.epsilon,
                compare=args.compare, return_initialization=True,
                return_unthresholded=True,
                revive_dead_targets=args.revive_dead_targets, revive_tol=args.revive_tol,
                revive_info=revive_info, loss_type=args.loss_type,
                penalty=args.penalty, mcp_delta=args.mcp_delta,
            )
            results.update(revive_info)
            results["W_init"] = W_init.tolist()
            results["W_init_success"] = init_success
            results["sol_success_perfect_l2"] = success
        else:
            train_index, test_index = heldout_split(len(X_std), args.seed)
            weights, _, unthresholded = notears_nonlinear(
                model, X_std[train_index], lambda1=args.lambda1, lambda2=args.lambda2,
                w_threshold=args.w_threshold, return_unthresholded=True,
                loss_type=args.loss_type, penalty=args.penalty, mcp_delta=args.mcp_delta,
            )
            predictive, profile, test_mse = gaussian_nll(
                model, torch.from_numpy(X_std[train_index]), torch.from_numpy(X_std[test_index])
            )
            results.update({
                "heldout_fraction": HELDOUT_FRACTION,
                f"nll_heldout_{label}": predictive,
                f"nll_heldout_profile_{label}": profile,
                f"mse_heldout_per_node_{label}": test_mse,
            })
        results[f"running_time_{label}"] = time.perf_counter() - start
        results[f"W_est_{label}"] = weights.tolist()
        results[f"W_est_unthresholded_{label}"] = unthresholded.tolist()
        results[f"h_est_{label}"] = float(linear._h(weights)[0])
        with torch.no_grad():
            # Training-fit NLL on the samples this fit actually used.
            data = torch.from_numpy(X_std if with_prior else X_std[train_index])
            data = data - data.mean(dim=0)
            results[f"loss_{label}"] = data_loss_for(args.loss_type)(model(data), data).item()
            results[f"nll_train_{label}"] = nv_loglik_loss(model(data), data).item()
        results[f"constraint_values_{label}"] = linear.evaluate_prior_values(
            weights, priors, args.w_threshold, args.compare, nofloor=True
        )
        satisfied, percentage = utils.evaluate_prior_knowledge(weights, priors)
        results[f"satisfied_{label}"] = satisfied
        results[f"satisfied_percentage_{label}"] = percentage
        if utils.is_dag(weights):
            results[f"acc_{label}"] = utils.count_accuracy(B_true, weights != 0)
            results["evaluation_status"][label] = {"status": "completed"}
        else:
            results["evaluation_status"][label] = {
                "status": "failed",
                "error_type": "ValueError",
                "error": "Estimated graph contains a directed cycle",
            }

    output = args.output
    if output is None:
        mode = "compare_lbfgsb" if args.compare else "lbfgsb"
        filename = (
            f"nonlinear_{args.prior_type}_{args.graph_type}{args.num_edges_per_node}_"
            f"d{d}_{args.sem_type}_n{args.num_samples}_rate{args.prior_rate}_"
            f"epsilon{args.epsilon}_seed{args.seed}_tau{args.tau}_{mode}_"
            f"derivative_threshold{args.w_threshold}_{args.loss_type}_unit_noise_lambda1{args.lambda1}_"
            f"lambda2{args.lambda2}{penalty_tag(args)}_derivative_order_init"
            f"{'_revive' if args.revive_dead_targets else ''}.json"
        )
        output = Path(__file__).resolve().parent.parent / f"nonlinear_{args.prior_type}_order_init" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=4) + "\n")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

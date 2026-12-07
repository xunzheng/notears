"""NOTEARS MLP with the hard structural priors from linear_hard."""

import numpy as np
import torch

from notears.nonlinear import NotearsMLP, squared_loss
from prior_notears import linear_hard
from prior_notears.lbfgsb_scipy import LBFGSBScipy
from prior_notears.nonlinear_derivative import predict_and_derivative_adjacency

__all__ = ["NotearsMLP", "notears_nonlinear"]


def _constraint_terms(priors, compare):
    """Select the same constraint groups as linear_hard.notears_linear."""
    equality = [
        (linear_hard._forbid_edges, priors.get("forbid_edge_pairs", [])),
        (linear_hard._forbid_paths, priors.get("forbid_path_pairs", [])),
        (linear_hard._forbid_trek, priors.get("forbid_trek_pairs", [])),
    ]
    paths = priors.get("exist_path_pairs", [])
    inequality = [
        (linear_hard._exist_edges, priors.get("exist_edge_pairs", [])),
        (linear_hard._exist_paths, [] if compare else paths),
        (linear_hard._exist_trek, priors.get("exist_trek_pairs", [])),
    ]
    return (
        [(fn, pairs) for fn, pairs in equality if len(pairs)],
        [(fn, pairs) for fn, pairs in inequality if len(pairs)],
        paths if compare else [],
    )


def _violation(values):
    return np.linalg.norm(values), np.max(np.abs(values), initial=0.0)


def notears_nonlinear(
    model: NotearsMLP,
    X: np.ndarray,
    prior_knowledge=None,
    *,
    lambda1=0.01,
    lambda2=0.01,
    max_iter=100,
    violation_tol=1e-8,
    rho_max=1e16,
    w_threshold=0.3,
    sharpness=50.0,
    epsilon=0.1,
    compare=False,
):
    """Fit Hard NOTEARS with RMS input derivatives for priors and graph output."""
    if max_iter < 1 or rho_max < 1:
        raise ValueError("max_iter and rho_max must both be at least 1")
    if not np.isfinite(w_threshold) or w_threshold < 0:
        raise ValueError("The derivative threshold must be finite and nonnegative")
    parameter = next(model.parameters())
    # The existing SciPy wrapper distributes parameters in the default dtype.
    if parameter.device.type != "cpu" or parameter.dtype != torch.get_default_dtype():
        raise ValueError("Use a CPU model with the current PyTorch default dtype")
    data = torch.as_tensor(X, dtype=parameter.dtype, device=parameter.device)

    equality, inequality, compare_paths = _constraint_terms(
        prior_knowledge or {}, compare
    )
    alpha = np.zeros(1 + len(equality) + bool(len(compare_paths)))
    beta = np.zeros(sum(len(pairs) for _, pairs in inequality))
    rho_e = rho_i = 1.0

    def constraints(weights, h):
        equality_terms = [fn(weights, pairs) for fn, pairs in equality]
        if len(compare_paths):
            value, grad = linear_hard._exist_paths2(
                weights, w_threshold, compare_paths, sharpness=sharpness, epsilon=10
            )
            # The solver uses the sum. The module-level helper returns the mean.
            equality_terms.append((len(compare_paths) * value, len(compare_paths) * grad))
        c_e = np.array([h, *(value for value, _ in equality_terms)])
        inequality_values = [
            fn(weights, w_threshold, pairs, **options)
            for fn, pairs, options in inequality_with_options
        ]
        c_i = epsilon - np.concatenate(inequality_values) if inequality_values else np.empty(0)
        return c_e, c_i, equality_terms

    def _options(fn):
        if fn is linear_hard._exist_edges:
            return {}
        if fn is linear_hard._exist_paths:
            return {"sharpness": sharpness, "nofloor": True}
        return {"sharpness": sharpness}

    inequality_with_options = [(fn, pairs, _options(fn)) for fn, pairs in inequality]

    def closure():
        optimizer.zero_grad()
        prediction, adjacency = predict_and_derivative_adjacency(model, data)
        weights = adjacency.detach().numpy()
        if not np.isfinite(weights).all():
            raise FloatingPointError("Non-finite MLP adjacency")
        h = model.h_func()
        h_value = h.detach().item()
        if not np.isfinite(h_value):
            raise FloatingPointError("Non-finite acyclicity constraint")
        c_e, c_i, equality_terms = constraints(weights, h_value)
        eq_multiplier = alpha + rho_e * c_e
        positive = np.maximum(beta + rho_i * c_i, 0.0)
        penalty = (
            alpha @ c_e + 0.5 * rho_e * (c_e @ c_e)
            + (positive @ positive - beta @ beta) / (2 * rho_i)
        )

        # Propagate the analytical prior gradients through the MLP input derivatives.
        grad = np.zeros(weights.size, dtype=weights.dtype)
        for multiplier, (_, term_grad) in zip(eq_multiplier[1:], equality_terms):
            grad += multiplier * term_grad
        offset = 0
        for fn, pairs, options in inequality_with_options:
            end = offset + len(pairs)
            _, term_grad = fn(weights, w_threshold, pairs, positive[offset:end], **options)
            grad -= term_grad
            offset = end

        loss = squared_loss(prediction, data)
        primal = loss + lambda1 * model.fc1_l1_reg() + 0.5 * lambda2 * model.l2_reg()
        objective = primal + primal.new_tensor(penalty)
        if not torch.isfinite(objective) or not np.isfinite(grad).all():
            raise FloatingPointError("Non-finite augmented objective or prior gradient")
        torch.autograd.backward(
            (primal, h, adjacency),
            (torch.ones_like(primal), h.new_tensor(eq_multiplier[0]),
             adjacency.new_tensor(grad.reshape(weights.shape))),
        )
        return objective

    l2_e = l2_i = np.inf
    for _ in range(max_iter):
        optimizer = LBFGSBScipy(model.parameters())
        while True:
            solution = optimizer.step(closure, finite_retry=True)
            if solution.overflow_retries:
                print(
                    f"L-BFGS-B finite retries: {solution.overflow_retries}; "
                    f"success={solution.success}; {solution.message}",
                    flush=True,
                )
            with torch.no_grad():
                _, adjacency = predict_and_derivative_adjacency(model, data)
                c_e, c_i, _ = constraints(adjacency.numpy(), model.h_func().item())
            if not np.isfinite(c_e).all() or not np.isfinite(c_i).all():
                raise FloatingPointError("Non-finite constraints after L-BFGS-B")
            new_l2_e, max_e = _violation(c_e)
            new_l2_i, max_i = _violation(np.maximum(c_i, 0.0))
            increase_e = max_e > violation_tol and new_l2_e > 0.25 * l2_e
            increase_i = max_i > violation_tol and new_l2_i > 0.25 * l2_i
            next_rho_e = min(10 * rho_e, rho_max) if increase_e else rho_e
            next_rho_i = min(10 * rho_i, rho_max) if increase_i else rho_i
            if (next_rho_e, next_rho_i) == (rho_e, rho_i):
                break
            rho_e, rho_i = next_rho_e, next_rho_i

        l2_e, l2_i = new_l2_e, new_l2_i
        if max(max_e, max_i) <= violation_tol:
            break
        alpha += rho_e * c_e
        beta = np.maximum(beta + rho_i * c_i, 0.0)

    with torch.no_grad():
        weights = predict_and_derivative_adjacency(model, data)[1].numpy()
    weights[weights < w_threshold] = 0.0
    return weights

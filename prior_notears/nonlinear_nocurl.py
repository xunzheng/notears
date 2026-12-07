"""Nonlinear NOTEARS with NoCurl potentials and structural priors."""

from functools import partial
import time

import networkx as nx
import numpy as np
import torch

from notears.nonlinear import NotearsMLP
from prior_notears import linear_nocurl_joint_order_repair as linear_nocurl
from prior_notears import utils
from prior_notears.lbfgsb_scipy import LBFGSBScipy
from prior_notears.nonlinear_derivative import predict_and_derivative_adjacency, sparsity_penalty
from prior_notears.nonlinear_order_init import (
    _gate_paths, data_loss_for, fit_order_initialization, nv_loglik_loss, reinitialize_nodes,
)
from prior_notears.repair_nocurl_order import repair_p0


PATH_MEASURES = ("expm", "gate", "bottleneck")


def _bottleneck_paths(W, w_thres, path_pairs, coefficient=None):
    """Max-min (widest) path strength B_ij = max_{paths i~>j} min_{edges} W_ab.

    B_ij >= t holds iff j is reachable from i in the graph thresholded at t, so
    the constraint B_ij >= epsilon (epsilon = t + margin) states path existence
    exactly, for any d and any number of weak edges (a max, not a sum, so weak
    paths never add up, and walks around cycles never beat simple paths).
    Computed by dynamic programming in a topological order of the support of
    W, which the fixed NoCurl order keeps acyclic. B is piecewise linear: its
    (sub)gradient is 1 on the bottleneck edge of the maximizing path and 0
    elsewhere, independent of the path length and of the other edges.
    w_thres is unused (same interface as the other exist-path measures).
    """
    W = np.abs(np.asarray(W, dtype=float))
    if len(path_pairs) == 0:
        return np.empty(0) if coefficient is None else (np.empty(0), np.zeros(W.size))
    d = len(W)
    support = W > 0
    # Kahn's algorithm on the support.
    indegree = support.sum(axis=0)
    ready = list(np.flatnonzero(indegree == 0))
    order = []
    while ready:
        u = ready.pop()
        order.append(u)
        for v in np.flatnonzero(support[u]):
            indegree[v] -= 1
            if indegree[v] == 0:
                ready.append(v)
    if len(order) < d:
        raise ValueError("Bottleneck path strength needs an acyclic support (fixed order)")
    sources = sorted({int(i) for i, _ in path_pairs})
    row = {s: k for k, s in enumerate(sources)}
    rows = np.arange(len(sources))
    strength = np.zeros((len(sources), d))
    strength[rows, sources] = np.inf
    bottleneck = np.full((len(sources), d, 2), -1, dtype=int)
    for v in order:
        parents = np.flatnonzero(support[:, v])
        if not parents.size:
            continue
        candidates = np.minimum(strength[:, parents], W[parents, v][None, :])
        best_index = candidates.argmax(axis=1)
        best = candidates[rows, best_index]
        better = best > strength[:, v]
        if not better.any():
            continue
        parent = parents[best_index]
        # The new edge (parent, v) is the bottleneck iff it is not stronger
        # than the best path into the parent.
        edge_is_bottleneck = W[parent, v] <= strength[rows, parent]
        new_bottleneck = np.where(edge_is_bottleneck[:, None],
                                  np.stack([parent, np.full_like(parent, v)], axis=1),
                                  bottleneck[rows, parent])
        strength[better, v] = best[better]
        bottleneck[better, v] = new_bottleneck[better]
    values = np.array([strength[row[int(i)], int(j)] for i, j in path_pairs])
    if coefficient is None:
        return values
    gradient = np.zeros_like(W)
    for k, (i, j) in enumerate(path_pairs):
        a, b = bottleneck[row[int(i)], int(j)]
        if values[k] > 0 and a >= 0:
            gradient[a, b] += coefficient[k]
    return values, gradient.reshape(-1)


def _soft_bottleneck_paths(W, w_thres, path_pairs, coefficient=None, beta=50.0):
    """Smoothing of the bottleneck path strength (used only by the solver).

    Same dynamic programme as _bottleneck_paths with both max and min replaced
    by log-sum-exp at temperature beta:
        m_uv = -(1/beta) log(exp(-beta b_u) + exp(-beta W_uv))   (soft-min)
        b_v  =  (1/beta) log sum_u exp(beta m_uv)                  (soft-max)
    Each node errs by at most log(#parents)/beta (max, upwards) or log(2)/beta
    (min, downwards), so |b - B| <= (d-1) log(d)/beta -> 0 as beta -> inf.
    It is NOT a valid feasibility certificate at finite beta (it can
    overestimate B); the AL checks feasibility with the exact
    _bottleneck_paths and anneals beta upward.
    """
    W = np.abs(np.asarray(W, dtype=float))
    if len(path_pairs) == 0:
        return np.empty(0) if coefficient is None else (np.empty(0), np.zeros(W.size))
    d = len(W)
    support = W > 0
    indegree = support.sum(axis=0)
    ready = list(np.flatnonzero(indegree == 0))
    order = []
    while ready:
        u = ready.pop()
        order.append(u)
        for v in np.flatnonzero(support[u]):
            indegree[v] -= 1
            if indegree[v] == 0:
                ready.append(v)
    if len(order) < d:
        raise ValueError("Bottleneck path strength needs an acyclic support (fixed order)")
    sources = sorted({int(i) for i, _ in path_pairs})
    row = {s: k for k, s in enumerate(sources)}
    weights = torch.tensor(W, dtype=torch.float64, requires_grad=coefficient is not None)
    is_source = torch.tensor(np.arange(d)[None, :] == np.array(sources)[:, None])
    minus_inf = torch.full((len(sources),), -np.inf, dtype=torch.float64)
    plus_inf = torch.full((len(sources),), np.inf, dtype=torch.float64)
    strength = {}
    for v in order:
        parents = np.flatnonzero(support[:, v])
        if parents.size:
            incoming = torch.stack([strength[int(u)] for u in parents], dim=1)
            edge = weights[parents, v][None, :].expand_as(incoming)
            # Soft-min on finite strengths; sources (+inf) give exactly W_uv,
            # unreachable parents (-inf) stay -inf. Infinite entries are
            # swapped for finite ones first so no NaN gradients leak.
            finite = torch.where(torch.isfinite(incoming), incoming, edge)
            soft_min = -torch.logsumexp(torch.stack((-beta * finite, -beta * edge)), dim=0) / beta
            candidates = torch.where(torch.isposinf(incoming), edge, soft_min)
            candidates = torch.where(torch.isneginf(incoming),
                                     torch.full_like(candidates, -np.inf), candidates)
            unreachable = torch.isneginf(candidates).all(dim=1)
            safe = torch.where(unreachable[:, None], torch.zeros_like(candidates), candidates)
            column = torch.where(unreachable, minus_inf,
                                 torch.logsumexp(beta * safe, dim=1) / beta)
        else:
            column = minus_inf
        strength[int(v)] = torch.where(is_source[:, v], plus_inf, column)
    values = torch.stack([strength[int(j)][row[int(i)]] for i, j in path_pairs])
    reachable = torch.isfinite(values)
    values_np = torch.where(reachable, values, torch.zeros_like(values)).detach().numpy()
    if coefficient is None:
        return values_np
    coefficient = torch.as_tensor(np.asarray(coefficient, dtype=float))
    objective = (coefficient[reachable] * values[reachable]).sum()
    if objective.requires_grad:
        objective.backward()
        gradient = weights.grad.numpy()
    else:
        gradient = np.zeros_like(W)
    return values_np, gradient.reshape(-1).copy()


class _PriorConstraints:
    """Reuse the linear NoCurl residuals and weighted adjacency gradients."""

    def __init__(self, priors, threshold, epsilon, sharpness, compare,
                 path_measure="expm", gate_sharpness=100.0, gate_center=None,
                 bottleneck_beta=0.0):
        self.threshold = threshold
        self.epsilon = epsilon
        self.bottleneck_beta = float(bottleneck_beta)
        self.smoothed = path_measure == "bottleneck" and not compare and bottleneck_beta > 0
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
                (partial(_gate_paths, gate_sharpness=gate_sharpness, gate_center=gate_center),
                 "exist_path_pairs")
            )
        elif path_measure == "bottleneck":
            # The constraint is the exact bottleneck B >= epsilon. With
            # bottleneck_beta > 0 the solver works on its log-sum-exp smoothing
            # at the current self.bottleneck_beta (annealed by the AL), while
            # residuals(exact=True) always evaluates the exact B.
            inequalities.append((self._bottleneck_measure, "exist_path_pairs"))
        else:
            inequalities.append(
                (partial(linear_nocurl._exist_paths, sharpness=sharpness, nofloor=True), "exist_path_pairs")
            )
        self.equalities = [(fn, priors[key]) for fn, key in equalities if len(priors.get(key, []))]
        self.inequalities = [
            (fn, priors[key])
            for fn, key in inequalities if len(priors.get(key, []))
        ]

    def _bottleneck_measure(self, W, w_thres, path_pairs, coefficient=None, exact=False):
        if exact or self.bottleneck_beta <= 0:
            return _bottleneck_paths(W, w_thres, path_pairs, coefficient)
        return _soft_bottleneck_paths(W, w_thres, path_pairs, coefficient,
                                      beta=self.bottleneck_beta)

    def residuals(self, weights, exact=False):
        """Residuals of the solver's (possibly smoothed) measure; exact=True
        evaluates the true constraints (exact bottleneck) for feasibility."""
        equalities = [fn(weights, pairs) for fn, pairs in self.equalities]
        inequalities = [
            self.epsilon - (fn(weights, self.threshold, pairs, exact=True)
                            if exact and fn == self._bottleneck_measure
                            else fn(weights, self.threshold, pairs))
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
        self.register_buffer("fc1_mask", mask.clone(), persistent=False)
        self.weight_bound = weight_bound
        self.load_state_dict(initial_model.state_dict())
        with torch.no_grad():
            self._set_fc1(self.fc1_pos.weight - self.fc1_neg.weight)

    @torch.no_grad()
    def _set_fc1(self, signed):
        """Write signed first-layer weights, projected onto the order mask."""
        signed = signed.masked_fill(~self.fc1_mask, 0)
        if self.weight_bound is not None:
            signed = signed.clamp(-self.weight_bound, self.weight_bound)
        self.fc1_pos.weight.copy_(signed.clamp_min(0))
        self.fc1_neg.weight.copy_((-signed).clamp_min(0))

    @torch.no_grad()
    def reinitialize_nodes(self, nodes, seed=0):
        """Fresh default initialization for `nodes`, masked by the fixed order.

        See nonlinear_order_init.reinitialize_nodes (shared with Soft).
        """
        reinitialize_nodes(self, nodes, seed=seed, fc1_mask=self.fc1_mask)
        self._set_fc1(self.fc1_pos.weight - self.fc1_neg.weight)


def _fit_nocurl(model, data, priors, *, op, tau, lambda1, lambda2,
                w_threshold, sharpness, epsilon, compare, max_iter, h_tol, rho_max, prior_tol=None,
                path_measure="expm", gate_sharpness=100.0, gate_center=None,
                bottleneck_beta=0.0, bottleneck_beta_max=None,
                revive_dead_targets=False, revive_tol=1e-3, revive_counts=None,
                loss_type="l2", penalty="l1", mcp_delta=0.2):
    constraints = _PriorConstraints(priors, w_threshold, epsilon, sharpness, compare,
                                    path_measure, gate_sharpness, gate_center,
                                    bottleneck_beta)
    hard = op == "hard" and bool(constraints.equalities or constraints.inequalities)
    data_loss = data_loss_for(loss_type)
    alpha = np.zeros(sum(len(pairs) for _, pairs in constraints.equalities))
    beta = np.zeros(sum(len(pairs) for _, pairs in constraints.inequalities))
    rho_e = rho_i = 1.0
    # Smoothing AL: the AL solves the smoothed problem at the current beta
    # (all decisions use the smoothed residuals); beta grows x10 with rho_i,
    # and while the smoothed constraints are met, up to beta_max. It stops when
    # beta = beta_max and the smoothed residuals are <= prior_tol. Since
    # |b^beta - B| <= (d-1) log(d) / beta_max < epsilon - threshold (beta_max =
    # 5000 for d <= 50), the exact B then exceeds the threshold, i.e. every
    # path survives thresholding (with prior_tol: need bound + prior_tol < margin).
    # The exact B is only logged.
    tol_i = h_tol if prior_tol is None else prior_tol
    beta_max = (constraints.bottleneck_beta if bottleneck_beta_max is None
                else max(float(bottleneck_beta_max), constraints.bottleneck_beta))

    def raise_beta():
        if constraints.smoothed and constraints.bottleneck_beta < beta_max:
            constraints.bottleneck_beta = min(10 * constraints.bottleneck_beta, beta_max)
            return True
        return False

    optimizer = LBFGSBScipy(model.parameters())

    def closure():
        optimizer.zero_grad()
        output, adjacency, derivative_l1 = predict_and_derivative_adjacency(
            model, data, return_derivative_l1=True
        )
        sparsity = sparsity_penalty(adjacency, derivative_l1, penalty=penalty,
                                    lambda1=lambda1, mcp_delta=mcp_delta)
        primal = data_loss(output, data) + sparsity + 0.5 * lambda2 * model.l2_reg()
        weights = adjacency.detach().numpy().astype(float, copy=False)
        c_e, c_i = constraints.residuals(weights)
        if hard:
            positive = np.maximum(beta + rho_i * c_i, 0.0)
            al_term = alpha @ c_e + 0.5 * rho_e * (c_e @ c_e)
            al_term += ((positive - beta) @ (positive + beta)) / (2 * rho_i)
            coeff_e = alpha + rho_e * c_e
            coeff_i = positive
        else:
            al_term = tau * (c_e.sum() + np.maximum(c_i, 0.0).sum())
            coeff_e = np.full_like(c_e, tau)
            coeff_i = tau * (c_i > 0)
        grad = constraints.gradient(weights, coeff_e, coeff_i)
        objective = primal + primal.new_tensor(al_term)
        if not torch.isfinite(objective) or not np.isfinite(grad).all():
            raise FloatingPointError("Non-finite NoCurl objective or prior gradient")
        torch.autograd.backward(
            (primal, adjacency), (torch.ones_like(primal), adjacency.new_tensor(grad))
        )
        return objective

    @torch.no_grad()
    def adjacency_matrix():
        return predict_and_derivative_adjacency(model, data)[1].numpy()

    history = []
    # Target node of every inequality (exist-path) residual, in residual order.
    inequality_targets = np.array(
        [int(j) for _, pairs in constraints.inequalities for _, j in pairs], dtype=int
    )
    revive_counts = {} if revive_counts is None else revive_counts
    # (node, rho_i) pairs already revived: at most one restart per node per
    # penalty level. The pre-AL revive counts as the rho_i = 1 level.
    revived_at = {(j, 1.0) for j in revive_counts}

    def revive_collapsed(weights, c_i, outer, rho):
        """Re-initialize targets of violated constraints whose MLP collapsed."""
        if not revive_dead_targets or not inequality_targets.size:
            return []
        violated = np.unique(inequality_targets[c_i > tol_i])
        nodes = [
            int(j) for j in violated
            if weights[:, j].max(initial=0.0) < revive_tol and (int(j), rho) not in revived_at
        ]
        if nodes:
            model.reinitialize_nodes(nodes, seed=len(revived_at) + 1)
            for j in nodes:
                revived_at.add((j, rho))
                revive_counts[j] = revive_counts.get(j, 0) + 1
            print(f"AL outer={outer} rho_i={rho:.0e}: revived collapsed prior targets {nodes}",
                  flush=True)
        return nodes

    if not hard:
        solution = optimizer.step(closure, finite_retry=True)
        return adjacency_matrix(), bool(solution.success), history

    previous_e = previous_i = np.inf
    converged = False
    for outer in range(max_iter):
        while True:
            solution = optimizer.step(closure, finite_retry=True)
            weights = adjacency_matrix()
            # c_i: residuals of the problem the AL solves (smoothed at the
            # current beta); c_i_exact: exact bottleneck, logged only.
            c_e, c_i = constraints.residuals(weights)
            c_i_exact = constraints.residuals(weights, exact=True)[1] if constraints.smoothed else c_i
            abs_e = np.abs(c_e)
            positive_i = np.maximum(c_i, 0.0)
            norm_e, norm_i = np.linalg.norm(abs_e), np.linalg.norm(positive_i)
            max_e, max_i = abs_e.max(initial=0.0), positive_i.max(initial=0.0)
            history.append({
                "outer": outer, "rho_e": rho_e, "rho_i": rho_i,
                "violated": int(np.count_nonzero(abs_e > h_tol) + np.count_nonzero(positive_i > tol_i)),
                "max_violation": float(max(max_e, max_i)),
                "max_edge_strength": float(weights.max(initial=0.0)),
                "num_edges": int(np.count_nonzero(weights >= w_threshold)),
                "lbfgs_success": bool(solution.success),
                "bottleneck_beta": constraints.bottleneck_beta if constraints.smoothed else None,
                "max_violation_exact": (float(np.maximum(c_i_exact, 0.0).max(initial=0.0))
                                        if constraints.smoothed else None),
            })
            print("AL outer={outer} rho_i={rho_i:.0e} violated={violated} "
                  "max_violation={max_violation:.3g} max_W={max_edge_strength:.2f} "
                  "edges={num_edges}".format(**history[-1])
                  + (f" beta={constraints.bottleneck_beta:.0e} exact_max_violation="
                     f"{history[-1]['max_violation_exact']:.3g}" if constraints.smoothed else ""),
                  flush=True)
            increase_e = max_e > h_tol and norm_e > 0.25 * previous_e and rho_e < rho_max
            stalled_i = max_i > tol_i and norm_i > 0.25 * previous_i
            # The AL is about to raise rho_i because the inequalities stalled.
            # A collapsed target gets no gradient from its constraints, so a
            # larger rho alone cannot help: first restart such nodes once at
            # this penalty level and re-solve.
            revived = revive_collapsed(weights, c_i, outer, rho_i) if stalled_i else []
            history[-1]["revived"] = revived
            if revived:
                continue
            increase_i = stalled_i and rho_i < rho_max
            if not (increase_e or increase_i):
                break
            if increase_e:
                rho_e = min(10 * rho_e, rho_max)
            if increase_i:
                rho_i = min(10 * rho_i, rho_max)
                raise_beta()
        if max_e <= h_tol and max_i <= tol_i:
            # Feasible for the current smoothing: stop once beta = beta_max,
            # otherwise sharpen it and re-solve at the same rho.
            if not raise_beta():
                converged = bool(solution.success)
                break
        previous_e, previous_i = norm_e, norm_i
        alpha += rho_e * c_e
        beta = np.maximum(beta + rho_i * c_i, 0.0)
    return adjacency_matrix(), converged, history


def notears_nonlinear(
    X, prior_knowledge=None, *, w_threshold=0.3, dims=None, bias=True, op="hard",
    lambda1=0.035, lambda2=0.01, tau=1.0,
    sharpness=50.0, epsilon=0.1, compare=False,
    path_measure="expm", gate_sharpness=100.0, gate_center=None, bottleneck_beta=0.0,
    bottleneck_beta_max=None, max_iter=100, h_tol=1e-8, prior_tol=None, rho_max=1e16,
    weight_bound=None,
    revive_dead_targets=False, revive_tol=1e-3, loss_type="l2",
    penalty="l1", mcp_delta=0.2,
    order=None, theta_init="order_fit", init_seed=None,
    return_initialization=False,
):
    """Order-based NoCurl fit with structural priors.

    Step 1 (order): the causal order is `order` (e.g. RESIT's, earliest node
    first) if given, otherwise the reachability order of our own order-guided
    MLP initialization. Either way it is repaired to respect every prior.
    Step 2 (theta_init="order_fit"): a default-initialized NOTEARS-MLP is fitted
    under the order mask without priors (the order makes it acyclic, so this is
    one plain L-BFGS fit). Step 3: the prior constraints are added and the
    augmented Lagrangian is warm-started from the step-2 solution.
    theta_init="projected" is the earlier variant that instead projects the
    step-1 initialization weights onto the order (only with our own order).
    """
    data = torch.as_tensor(X, dtype=torch.get_default_dtype(), device="cpu")
    if data.ndim != 2 or min(data.shape) < 1 or not torch.isfinite(data).all():
        raise ValueError("X must be a finite, nonempty sample-by-node matrix")
    if op not in ("soft", "hard"):
        raise ValueError("op must be 'soft' or 'hard'")
    if path_measure not in PATH_MEASURES:
        raise ValueError(f"path_measure must be one of {PATH_MEASURES}")
    if path_measure == "bottleneck" and op != "hard":
        raise ValueError("path_measure='bottleneck' needs the fixed order of op='hard'")
    if not np.isfinite(bottleneck_beta) or bottleneck_beta < 0:
        raise ValueError("bottleneck_beta must be finite and nonnegative (0 = hard max)")
    if bottleneck_beta_max is not None and (not np.isfinite(bottleneck_beta_max)
                                            or bottleneck_beta_max < bottleneck_beta):
        raise ValueError("bottleneck_beta_max must be finite and >= bottleneck_beta")
    if gate_center is not None and (not np.isfinite(gate_center) or gate_center <= 0):
        raise ValueError("gate_center must be positive and finite")
    if not np.isfinite(w_threshold) or w_threshold < 0:
        raise ValueError("The derivative threshold must be finite and nonnegative")
    if max_iter < 1 or not np.isfinite(h_tol) or h_tol < 0 or not np.isfinite(rho_max) or rho_max < 1:
        raise ValueError("Invalid iteration limit, feasibility tolerance, or rho limit")
    if prior_tol is not None and (not np.isfinite(prior_tol) or prior_tol < 0):
        raise ValueError("prior_tol must be finite and nonnegative")
    if weight_bound is not None and (not np.isfinite(weight_bound) or weight_bound <= 0):
        raise ValueError("weight_bound must be positive and finite")
    d = data.shape[1]
    dims = [d, 10, 1] if dims is None else dims
    if len(dims) < 2 or dims[0] != d or dims[-1] != 1 or any(width < 1 for width in dims):
        raise ValueError("dims must start with the number of nodes and end in 1")
    priors = {} if prior_knowledge is None else prior_knowledge
    if theta_init not in ("order_fit", "projected"):
        raise ValueError("theta_init must be 'order_fit' or 'projected'")
    if order is not None and theta_init == "projected":
        raise ValueError("theta_init='projected' needs our own initialization order")

    exist_paths = priors.get("exist_path_pairs", [])
    required_order = [*priors.get("exist_edge_pairs", []), *exist_paths]
    fit_kwargs = dict(op=op, tau=tau, lambda1=lambda1, lambda2=lambda2,
                      w_threshold=w_threshold, sharpness=sharpness, epsilon=epsilon,
                      compare=compare, max_iter=max_iter, h_tol=h_tol, prior_tol=prior_tol,
                      rho_max=rho_max,
                      path_measure=path_measure, gate_sharpness=gate_sharpness,
                      gate_center=gate_center, bottleneck_beta=bottleneck_beta,
                      bottleneck_beta_max=bottleneck_beta_max, loss_type=loss_type,
                      penalty=penalty, mcp_delta=mcp_delta)

    # ---- Step 1: causal order -------------------------------------------
    start = time.perf_counter()
    order_info = {}
    if order is None:
        order_source = "init"
        initial_model = NotearsMLP(dims, bias=bias)
        W_init_raw, init_success = fit_order_initialization(
            initial_model, data, exist_paths,
            lambda1=lambda1, lambda2=lambda2, max_iter=max_iter,
            h_tol=h_tol, rho_max=rho_max, fit_without_paths=True, loss_type=loss_type,
            penalty=penalty, mcp_delta=mcp_delta,
        )
        W_init = np.where(W_init_raw >= w_threshold, W_init_raw, 0.0)
        graph = nx.from_numpy_array(W_init != 0, create_using=nx.DiGraph)
        closure = nx.transitive_closure(graph, reflexive=None)
        reachability = nx.to_numpy_array(closure, nodelist=range(d), dtype=int)
        p_original = linear_nocurl.potential_from_connectivity(reachability)
        # Thresholded reachability gives the primary order; the unthresholded
        # initialization only orders nodes whose potentials tie.
        p_tiebroken = _break_potential_ties(p_original, W_init_raw)
        order_info.update({
            "W_order_estimation": W_init,
            "W_order_estimation_unthresholded": W_init_raw,
            "W_order_estimation_success": np.asarray(init_success),
            "reachability_matrix": reachability,
            "p_init_original": p_original,
        })
    else:
        order_source = "external"
        order = [int(v) for v in order]
        if sorted(order) != list(range(d)):
            raise ValueError("order must be a permutation of the node indices")
        p_tiebroken = np.empty(d)
        p_tiebroken[order] = np.arange(d, dtype=float)
        initial_model = None
    p_repaired = repair_p0(p_tiebroken, required_order)
    # Only the order of p is used, so encode it as ranks 0..d-1: every
    # allowed direction then has a unit gap instead of a floating-point one.
    p_init = _rank_potentials(p_repaired)
    causal_order = np.argsort(p_init, kind="stable")
    order_repaired = bool(np.any(np.argsort(p_tiebroken, kind="stable") != causal_order))
    if order_repaired:
        print("Step 1: order repaired to respect the priors", flush=True)
    time_order = time.perf_counter() - start

    # ---- Step 2: fit under the order without priors ---------------------
    start = time.perf_counter()
    init_fit_history = []
    init_fit_success = None
    if theta_init == "order_fit":
        with torch.random.fork_rng(devices=[]):
            if init_seed is not None:
                torch.manual_seed(init_seed)
            default_model = NotearsMLP(dims, bias=bias)
        model = _NoCurlMLP(dims, bias, p_init, weight_bound, default_model)
        W_init_fit_raw, init_fit_success, init_fit_history = _fit_nocurl(
            model, data, {}, **fit_kwargs
        )
        W_init_fit = np.where(W_init_fit_raw >= w_threshold, W_init_fit_raw, 0.0)
        with torch.no_grad():
            prediction = predict_and_derivative_adjacency(model, data)[0]
            nll_init_fit = nv_loglik_loss(prediction, data).item()
    else:
        model = _NoCurlMLP(dims, bias, p_init, weight_bound, initial_model)
        with torch.no_grad():
            W_init_fit_raw = predict_and_derivative_adjacency(model, data)[1].numpy()
        W_init_fit = np.where(W_init_fit_raw >= w_threshold, W_init_fit_raw, 0.0)
        nll_init_fit = None
    time_init_fit = time.perf_counter() - start

    # ---- Step 3: add the prior constraints (warm-started AL) ------------
    start = time.perf_counter()
    # A prior target whose MLP has collapsed (all incoming derivatives ~0)
    # makes its exist-path constraints active with zero gradient, so the AL
    # can never satisfy them. Optionally restart those nodes from the
    # default initialization.
    targets = sorted({int(j) for _, j in required_order})
    W_projected = W_init_fit_raw
    dead_targets = [j for j in targets if W_projected[:, j].max(initial=0.0) < revive_tol]
    revived = dead_targets if revive_dead_targets else []
    model.reinitialize_nodes(revived)
    revive_counts = {j: 1 for j in revived}
    if dead_targets:
        print(f"Dead prior targets (max incoming strength < {revive_tol}): {dead_targets}; "
              f"{'revived' if revived else 'not revived'}", flush=True)
    unthresholded, success, al_history = _fit_nocurl(
        model, data, priors, revive_dead_targets=revive_dead_targets,
        revive_tol=revive_tol, revive_counts=revive_counts, **fit_kwargs,
    )
    time_al = time.perf_counter() - start
    weights = unthresholded.copy()
    weights[weights < w_threshold] = 0
    if op == "hard" and any(len(pairs) for pairs in priors.values()):
        satisfied, _ = utils.evaluate_prior_knowledge(weights, priors)
        success = success and satisfied == sum(len(pairs) for pairs in priors.values())
    if return_initialization:
        constraints = _PriorConstraints(priors, w_threshold, epsilon, sharpness, compare,
                                        path_measure, gate_sharpness, gate_center,
                                        bottleneck_beta)
        c_e, c_i = constraints.residuals(unthresholded, exact=True)
        with torch.no_grad():
            prediction = predict_and_derivative_adjacency(model, data)[0]
            nll_train = nv_loglik_loss(prediction, data).item()
            loss_train = data_loss_for(loss_type)(prediction, data).item()
        init_satisfied, init_percentage = (
            utils.evaluate_prior_knowledge(W_init_fit, priors)
            if any(len(pairs) for pairs in priors.values()) else (0, 100.0)
        )
        return weights, success, {
            "nll_train": nll_train,
            "loss_train": loss_train,
            "order_source": order_source,
            "theta_init": theta_init,
            "causal_order": causal_order,
            "order_repaired_for_priors": order_repaired,
            **order_info,
            # Step 2: the warm start of the AL (order-masked fit without priors
            # for theta_init="order_fit"; projected step-1 weights otherwise).
            "W_init": W_init_fit,
            "W_init_unthresholded": W_init_fit_raw,
            "W_init_success": init_fit_success,
            "W_init_satisfied": init_satisfied,
            "W_init_satisfied_percentage": init_percentage,
            "nll_train_init": nll_init_fit,
            "init_fit_history": init_fit_history,
            "running_time_order": time_order,
            "running_time_init_fit": time_init_fit,
            "running_time_al": time_al,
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
            # Bottleneck: min over priors of exact B_ij - threshold (> 0 means
            # every prior path survives thresholding; guaranteed by the bound).
            "bottleneck_min_slack_over_threshold": (
                float(epsilon - c_i.max() - w_threshold)
                if path_measure == "bottleneck" and c_i.size else None),
            "dead_prior_targets": np.asarray(dead_targets, dtype=int),
            "revived_prior_targets": np.asarray(revived, dtype=int),
            "revive_counts": {str(j): n for j, n in sorted(revive_counts.items())},
            "al_history": al_history,
        }
    return weights, success


def pipeline_tag(args):
    """Filename tag of the order source and theta initialization ('' = earlier default)."""
    if args.order_source == "init" and args.theta_init == "projected":
        return ""
    return f"_order{args.order_source}_{args.theta_init}"


def main():
    import json
    from pathlib import Path

    from prior_notears.nonlinear_order_init import (
        experiment_parser, penalty_tag, simulate_experiment,
    )

    parser = experiment_parser(__doc__, lambda1_default=0.035)
    parser.add_argument("--op", choices=("soft", "hard"), default="hard")
    parser.add_argument("--path_measure", choices=PATH_MEASURES, default="expm",
                        help="exist-path strength: expm(softplus), gated (I-G)^-1 - I, or "
                             "bottleneck (max over paths of the min edge; use epsilon = "
                             "threshold + margin, e.g. 0.25)")
    parser.add_argument("--gate_sharpness", type=float, default=100.0)
    parser.add_argument("--bottleneck_beta", type=float, default=0.0,
                        help="bottleneck only: 0 = solve the exact bottleneck directly; > 0 = "
                             "smoothing AL starting at this log-sum-exp temperature")
    parser.add_argument("--prior_tol", type=float, default=None,
                        help="AL feasibility tolerance of the exist-path inequalities "
                             "(default: h_tol = 1e-8); bottleneck guarantee needs "
                             "(d-1)log(d)/beta_max + prior_tol < epsilon - threshold")
    parser.add_argument("--bottleneck_beta_max", type=float, default=None,
                        help="bottleneck smoothing: beta grows x10 with rho up to this value "
                             "(default: keep beta fixed); feasibility always uses the exact B")
    parser.add_argument("--gate_center", type=float, default=None,
                        help="gate switch point c (default: the derivative threshold t)")
    parser.add_argument("--revive_dead_targets", action="store_true",
                        help="re-initialize prior targets whose MLP collapsed to ~0 before the AL fit")
    parser.add_argument("--revive_tol", type=float, default=1e-3)
    parser.add_argument("--order_source", choices=("init", "resit"), default="init",
                        help="step-1 causal order: our order-guided initialization or a RESIT result")
    parser.add_argument("--order_file", type=Path, default=None,
                        help="RESIT result JSON of the same data set (for --order_source resit)")
    parser.add_argument("--theta_init", choices=("order_fit", "projected"), default="order_fit",
                        help="order_fit: default MLP fitted under the order without priors; "
                             "projected: earlier variant projecting the step-1 weights")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    B_true, W_true, X, X_std, priors = simulate_experiment(args)

    order = None
    order_extra = {}
    if args.order_source == "resit":
        if args.order_file is None:
            parser.error("--order_source resit needs --order_file")
        resit = json.loads(args.order_file.read_text())
        # The order must come from the same simulated data set and priors.
        if (not np.array_equal(np.asarray(resit["B_true"]), B_true)
                or resit.get("prior_knowledge_perfect_l2") != json.loads(json.dumps(priors))):
            raise ValueError(f"{args.order_file} does not match this data set / prior set")
        order = resit["causal_order_prior_perfect_resit"]
        order_extra = {
            "order_file": str(args.order_file),
            "resit_causal_order": order,
            "running_time_order_resit": resit.get("running_time_prior_perfect_resit"),
        }

    start = time.perf_counter()
    weights, success, initialization = notears_nonlinear(
        X_std, priors, op=args.op, lambda1=args.lambda1, lambda2=args.lambda2,
        tau=args.tau, epsilon=args.epsilon, w_threshold=args.w_threshold,
        compare=args.compare, path_measure=args.path_measure,
        gate_sharpness=args.gate_sharpness, gate_center=args.gate_center,
        bottleneck_beta=args.bottleneck_beta, bottleneck_beta_max=args.bottleneck_beta_max,
        prior_tol=args.prior_tol,
        revive_dead_targets=args.revive_dead_targets, revive_tol=args.revive_tol,
        loss_type=args.loss_type, penalty=args.penalty, mcp_delta=args.mcp_delta,
        order=order, theta_init=args.theta_init, init_seed=args.seed,
        return_initialization=True,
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
        "sparsity_regularizer": ("mean_absolute_input_derivative" if args.penalty == "l1"
                                 else "quasi_mcp_rms_input_derivative"),
        "penalty": args.penalty,
        "mcp_delta": args.mcp_delta,
        "lambda2": args.lambda2,
        "tau": args.tau,
        "epsilon": args.epsilon,
        "compare": args.compare,
        "path_measure": args.path_measure,
        "gate_sharpness": args.gate_sharpness if args.path_measure == "gate" else None,
        "gate_center": ((args.w_threshold if args.gate_center is None else args.gate_center)
                        if args.path_measure == "gate" else None),
        "bottleneck_beta": args.bottleneck_beta if args.path_measure == "bottleneck" else None,
        "prior_tol": args.prior_tol,
        "bottleneck_beta_max": (args.bottleneck_beta_max if args.path_measure == "bottleneck"
                                else None),
        "revive_dead_targets": args.revive_dead_targets,
        "revive_tol": args.revive_tol,
        "edge_strength": "rms_input_derivative",
        "w_threshold": args.w_threshold,
        "first_layer_initialization": ("order_masked_fit_without_priors"
                                       if args.theta_init == "order_fit"
                                       else "order_init_projected_weights"),
        "order_initialization": ("resit" if args.order_source == "resit"
                                 else "nonlinear_order_init"),
        "potential_optimization": "fixed",
        f"W_est_{label}": weights.tolist(),
        f"sol_success_{label}": success,
        f"running_time_{label}": elapsed,
        f"satisfied_{label}": satisfied,
        f"satisfied_percentage_{label}": percentage,
        f"acc_{label}": utils.count_accuracy(B_true, weights != 0),
    }
    results.update({
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in initialization.items()
    })
    results.update(order_extra)
    results["order_source"] = args.order_source
    # Step-2 result evaluated like the final estimate (the "prior only in the
    # order" ablation when theta_init=order_fit).
    results["acc_init"] = utils.count_accuracy(B_true, initialization["W_init"] != 0)

    output = args.output
    if output is None:
        mode = f"{args.op}_compare" if args.compare else args.op
        filename = (
            f"nonlinear_nocurl_{args.prior_type}_{args.graph_type}{args.num_edges_per_node}_"
            f"d{args.num_nodes}_{args.sem_type}_n{args.num_samples}_rate{args.prior_rate}_"
            f"epsilon{args.epsilon}_seed{args.seed}_tau{args.tau}_{mode}_"
            f"derivative_threshold{args.w_threshold}_{args.loss_type}_unit_noise_lambda1{args.lambda1}_lambda2{args.lambda2}{penalty_tag(args)}_mlp_derivative_order_init_fixed_p{pipeline_tag(args)}.json"
        )
        root = Path(__file__).resolve().parent.parent
        output = root / f"nonlinear_nocurl_{args.prior_type}" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=4) + "\n")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()

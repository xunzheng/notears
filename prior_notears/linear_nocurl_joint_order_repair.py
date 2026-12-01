"""NoCurl Joint with prior-consistent initial potentials."""

from functools import partial

import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
from scipy.special import expit

from prior_notears.repair_nocurl_order import repair_p0


def _minimize_finite(fun, x0, bounds, max_retries=16, max_restarts=32,
                     gtol=1e-5):
    """Recover from overflow without treating temporary bounds as convergence.

    Recenter on improving finite solutions and check stationarity against the
    original bounds. Return success=False on stagnation or the restart limit.
    """
    evaluations = 0

    def checked_fun(x):
        nonlocal evaluations
        evaluations += 1
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            value, gradient = fun(x)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError('Non-finite objective or gradient')
        return value, gradient

    center = np.asarray(x0, dtype=float).copy()
    # Shrinking a search region cannot repair an invalid starting point.
    center_value, _ = checked_fun(center)
    lower = np.array([-np.inf if lo is None else lo for lo, _ in bounds])
    upper = np.array([np.inf if hi is None else hi for _, hi in bounds])
    widths = upper - lower
    full_radius = float(widths.max())
    # The first joint solve uses its original unbounded coordinates.
    # On overflow, switch to a finite neighborhood of the current point.
    retry_radius = max(1.0, np.max(np.abs(center)), widths[np.isfinite(widths)].max(initial=0.0))
    radius = full_radius
    overflow_retries = 0
    iterations = 0

    for restart in range(max_restarts + 1):
        for attempt in range(max_retries + 1):
            trial_bounds = list(zip(np.maximum(lower, center - radius),
                                    np.minimum(upper, center + radius)))
            try:
                sol = sopt.minimize(
                    checked_fun, center, method='L-BFGS-B', jac=True,
                    bounds=trial_bounds,
                    options={"maxls": 100, "ftol": 1e-15, "gtol": gtol},
                )
                if not np.all(np.isfinite(sol.x)):
                    raise FloatingPointError('Non-finite optimizer weights')
                sol.fun, sol.jac = checked_fun(sol.x)
                break
            except FloatingPointError as exc:
                if attempt == max_retries:
                    raise FloatingPointError(
                        'Unable to find a finite inner solve after shrinking the search region'
                    ) from exc
                overflow_retries += 1
                radius = 0.5 * (radius if np.isfinite(radius) else retry_radius)
                print(f'Non-finite optimizer trial; retrying with radius={radius:g}',
                      flush=True)

        iterations += sol.nit
        sol.nit = iterations
        sol.nfev = evaluations
        sol.overflow_retries = overflow_retries
        sol.search_radius = radius
        sol.restarts = restart
        # Ignore convergence at artificial bounds: use the original bounds.
        projected = sol.x - np.clip(sol.x - sol.jac, lower, upper)
        sol.projected_gradient_inf = float(np.max(np.abs(projected)))
        if sol.projected_gradient_inf <= gtol:
            sol.success = True
            sol.status = 0
            sol.message = 'Converged under the original bounds'
            return sol

        moved = np.any(sol.x != center)
        if not moved or sol.fun >= center_value or restart == max_restarts:
            sol.success = False
            sol.status = 1
            sol.message = (
                'Restart limit reached before convergence under original bounds'
                if restart == max_restarts else
                'Stalled before convergence under original bounds'
            )
            return sol

        # Continue from the accepted finite point with original bounds restored.
        center = sol.x.copy()
        center_value = float(sol.fun)
        radius = full_radius

def softplus(x, sharpness=50.0):
    return np.logaddexp(0.0, sharpness * x) / sharpness


def _forbid_edges(W, edge_pairs, coefficient=None):
    """forbid edges from the list of index pairs.

    Args:
        W (np.ndarray): [d, d] weight matrix
        pairs (list): List of (i, j) edge pairs

    Returns:
        float: Values Sum of W[i, j] for each (i, j) pair
    """
    if len(edge_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)
    e = np.array([W[i, j] ** 2 for i, j in edge_pairs])
    if coefficient is None:
        return e
    coefficient = np.asarray(coefficient, dtype=float)
    if coefficient.shape != (len(edge_pairs),):
        raise ValueError("Provide one coefficient per edge pair")
    grad_W = np.zeros_like(W)
    for k, (i, j) in enumerate(edge_pairs):
        grad_W[i, j] += coefficient[k] * 2.0 * W[i, j]
    return e, grad_W.reshape(-1)


def _exist_edges(W, w_thres, edge_pairs, coefficient=None):
    """Return edge values and their coefficient-weighted gradient."""
    if len(edge_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)
    values = np.array([W[i, j] ** 2 - w_thres ** 2 for i, j in edge_pairs])
    if coefficient is None:
        return values
    coefficient = np.asarray(coefficient, dtype=float)
    if coefficient.shape != (len(edge_pairs),):
        raise ValueError("Provide one coefficient per edge pair")
    grad_W = np.zeros_like(W)
    for k, (i, j) in enumerate(edge_pairs):
        grad_W[i, j] += coefficient[k] * 2.0 * W[i, j]
    return values, grad_W.reshape(-1)


def _forbid_paths(W, path_pairs, coefficient=None):
    """Return path penalties and optionally their weighted gradient."""
    W = np.asarray(W, dtype=float)

    if coefficient is not None:
        coefficient = np.asarray(coefficient, dtype=float)
        if coefficient.shape != (len(path_pairs),):
            raise ValueError("Provide one coefficient per path pair")

    if len(path_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)

    A = W * W
    E = slin.expm(A)
    values = np.array([E[i, j] for i, j in path_pairs])

    if coefficient is None:
        return values

    M = np.zeros_like(W)
    for k, (i, j) in enumerate(path_pairs):
        M[i, j] += coefficient[k]

    grad_A = slin.expm_frechet(
        A.T, M, compute_expm=False
    )
    grad_W = 2.0 * W * grad_A

    return values, grad_W.reshape(-1)


def _exist_paths(W, w_thres, path_pairs, coefficient=None, sharpness=50.0,
                 nofloor=False):
    """Return path values and their coefficient-weighted gradient.

    nofloor=True shifts A by softplus(-w_thres**2) so that A(W=0) = 0 and
    absent edges cannot accumulate into path values through expm.
    """
    W = np.asarray(W, dtype=float)
    if coefficient is not None:
        coefficient = np.asarray(coefficient, dtype=float)
        if coefficient.shape != (len(path_pairs),):
            raise ValueError("Provide one coefficient per path pair")

    if len(path_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)


    X = W * W - w_thres * w_thres
    A = softplus(X, sharpness)
    if nofloor:
        A = A - softplus(-w_thres * w_thres, sharpness)
    E = slin.expm(A)

    values = np.array([E[i, j] for i, j in path_pairs])
    if coefficient is None:
        return values

    grad_E = np.zeros_like(E)
    for k, (i, j) in enumerate(path_pairs):
        grad_E[i, j] += coefficient[k]

    # Differentiate through the matrix exponential once.
    grad_A = slin.expm_frechet(
        A.T,
        grad_E,
        compute_expm=False,
    )

    # Chain rule through A = softplus(W**2 - w_thres**2).
    dA_dX = expit(sharpness * X)
    grad_W = grad_A * dA_dX * (2.0 * W)

    return values, grad_W.reshape(-1)


def _exist_paths2(W, path_pairs, coefficient=None, *, w_thres, epsilon=10):
    """Return masked missing-path penalties and optionally their weighted gradient.

    p = sum_{k=1}^d abs(W)^k, using matrix powers.
    b[i, j] is one iff no walk of length 1 through d exists in
    the thresholded adjacency (abs(W) >= w_thres).
    Each penalty is b * max(epsilon - p, 0).
    w_thres sets the mask threshold and epsilon sets the residual margin.

    The hard mask has zero
    derivative away from threshold crossings and is generally discontinuous
    at crossings. At W == 0, use zero as the abs subgradient.
    """
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")
    if len(path_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)

    d = W.shape[0]
    A = np.abs(W)
    powers = [np.eye(d)]
    p = np.zeros_like(W)
    adjacency = A >= w_thres
    reachable = np.zeros_like(adjacency)
    walk = np.eye(d, dtype=bool)
    for _ in range(d):
        powers.append(powers[-1] @ A)
        p += powers[-1]
        # Boolean matrix products avoid overflow from counting walks.
        walk = walk @ adjacency
        reachable |= walk

    b = ~reachable
    X = epsilon - p
    penalties = b * np.maximum(X, 0.0)
    values = np.array([penalties[i, j] for i, j in path_pairs])
    if coefficient is None:
        return values
    coefficient = np.asarray(coefficient, dtype=float)
    if coefficient.shape != values.shape:
        raise ValueError("Provide one coefficient per path pair")

    grad_p = np.zeros_like(W)
    for (i, j), weight in zip(path_pairs, coefficient):
        if b[i, j] and X[i, j] > 0:
            grad_p[i, j] -= weight

    # Reverse through P_k = P_{k-1} @ A and p = sum_k P_k.
    grad_A = np.zeros_like(W)
    grad_power = np.zeros_like(W)
    for k in range(d, 0, -1):
        grad_power += grad_p
        grad_A += powers[k - 1].T @ grad_power
        grad_power = grad_power @ A.T

    return values, (grad_A * np.sign(W)).reshape(-1)


def _forbid_trek(W, trek_pairs, coefficient=None):
    """Return trek penalties and optionally their weighted gradient."""
    W = np.asarray(W, dtype=float)

    if coefficient is not None:
        coefficient = np.asarray(coefficient, dtype=float)
        if coefficient.shape != (len(trek_pairs),):
            raise ValueError("Provide one coefficient per trek pair")

    if len(trek_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)

    A = W * W
    E = slin.expm(A)
    T = E.T @ E
    values = np.array([T[i, j] for i, j in trek_pairs])

    if coefficient is None:
        return values

    M = np.zeros_like(W)
    for k, (i, j) in enumerate(trek_pairs):
        M[i, j] += coefficient[k]

    grad_E = E @ (M + M.T)
    grad_A = slin.expm_frechet(
        A.T, grad_E, compute_expm=False
    )
    grad_W = 2.0 * W * grad_A

    return values, grad_W.reshape(-1)


def _exist_trek(W, w_thres, trek_pairs, coefficient=None, sharpness=50.0):
    """Return trek values and their coefficient-weighted gradient.

    coefficient[k] weights the gradient for trek_pairs[k].
    weighted_grad has shape (W.size,).
    """
    W = np.asarray(W, dtype=float)
    if coefficient is not None:
        coefficient = np.asarray(coefficient, dtype=float)
        if coefficient.shape != (len(trek_pairs),):
            raise ValueError("Provide one coefficient per path pair")

    if len(trek_pairs) == 0:
        if coefficient is None:
            return np.empty(0)
        return np.empty(0), np.zeros(W.size)

    X = W * W - w_thres * w_thres
    A = softplus(X, sharpness)
    E = slin.expm(A)
    T = E.T @ E

    values = np.empty(len(trek_pairs), dtype=float)

    # Accumulate sum_k coefficient[k] * dv_k/dE.
    grad_E = np.zeros_like(E)
    values = np.array([T[i, j] for i, j in trek_pairs])
    if coefficient is None:
        return values
    for k, (i, j) in enumerate(trek_pairs):
        c = coefficient[k]
        # When i == j, both additions accumulate into the same column.
        grad_E[:, i] += c * E[:, j]
        grad_E[:, j] += c * E[:, i]


    # Differentiate through the matrix exponential once.
    grad_A = slin.expm_frechet(
        A.T,
        grad_E,
        compute_expm=False,
    )

    # Chain rule through A = softplus(W**2 - w_thres**2).
    dA_dX = expit(sharpness * X)
    grad_W = grad_A * dA_dX * (2.0 * W)

    return values, grad_W.reshape(-1)


def _loss(W, X, loss_type):
    """Evaluate value and gradient of loss."""
    M = X @ W
    if loss_type == 'l2':
        R = X - M
        loss = 0.5 / X.shape[0] * (R ** 2).sum()
        G_loss = - 1.0 / X.shape[0] * X.T @ R
        return loss, G_loss
    elif loss_type == 'likelihood':
        R = X - M
        residual_var = np.mean(R ** 2, axis=0)
        A = np.eye(W.shape[0]) - W
        det_sign, log_det = np.linalg.slogdet(A)
        if det_sign == 0 or np.any(residual_var <= 0):
            return np.inf, np.zeros(W.size, dtype=W.dtype)
        loss = 0.5 * np.log(residual_var).sum() - log_det
        G_loss = -(X.T @ R) / (X.shape[0] * residual_var)
        G_loss += np.linalg.inv(A).T
        return loss, G_loss.ravel()


def potential_from_connectivity(connectivity):
    """Project binary reachability onto potentials as in DAG-NoCurl's BPR.py."""
    connectivity = np.asarray(connectivity)
    if (
        connectivity.ndim != 2
        or connectivity.shape[0] == 0
        or connectivity.shape[0] != connectivity.shape[1]
    ):
        raise ValueError("connectivity must be a nonempty square matrix")
    if not np.all((connectivity == 0) | (connectivity == 1)):
        raise ValueError("connectivity entries must be 0 or 1")

    d = connectivity.shape[0]
    preX = connectivity.astype(float)
    asymX = preX - preX.transpose()

    preM = np.ones([d - 1, d - 1])
    for i in range(d - 1):
        preM[i, i] = -(d - 1)
    preb = np.sum(asymX, axis=1)

    prephi = np.linalg.solve(preM, preb[0:d - 1])
    phi = np.zeros(d)
    phi[0:d - 1] = prephi
    return phi


def _joint_adjacency(parameters, pairs, d, gradient=None, lambda1=0.0):
    """Evaluate the NoCurl graph, or pull back a gradient through its bounds."""
    pair_count = len(pairs[0])
    positive, negative = np.split(parameters[:2 * pair_count], 2)
    phi = np.append(parameters[2 * pair_count:], 0.0)
    i, j = pairs
    gaps = phi[j] - phi[i]
    forward = gaps > 0
    source = np.where(forward, i, j)
    target = np.where(forward, j, i)
    scale = np.abs(gaps)
    # Cap the effective split weights, as in the fixed-phi subproblem.
    raw_positive, raw_negative = positive * scale, negative * scale
    pos = np.minimum(raw_positive, 5.0)
    neg = np.minimum(raw_negative, 5.0)
    if gradient is None:
        W = np.zeros((d, d))
        W[source, target] = pos - neg
        return W, pos.sum() + neg.sum()

    edge_gradient = gradient[source, target]
    pos_gradient = (edge_gradient + lambda1) * (raw_positive <= 5.0)
    neg_gradient = (lambda1 - edge_gradient) * (raw_negative <= 5.0)
    gap_gradient = (pos_gradient * positive + neg_gradient * negative) * np.sign(gaps)
    phi_gradient = np.zeros(d)
    np.add.at(phi_gradient, i, -gap_gradient)
    np.add.at(phi_gradient, j, gap_gradient)
    return np.concatenate((pos_gradient * scale, neg_gradient * scale, phi_gradient[:-1]))


def notears_linear(
    X, reachability_matrix, lambda1, loss_type, tau, prior_knowledge=None,
    w_threshold=0.3, sharpness=50.0, epsilon=1e-1, compare=False,
    op="soft", max_iter=100, h_tol=1e-8, rho_max=1e16,
    *, return_potentials=False, return_unthresholded=False, repair_order=True,
    W_init=None,
):
    """Fit a DAG and return (thresholded W, convergence flag).

    reachability_matrix[i, j] is 1 if node i can reach node j by a directed
    path, with rows and columns in X's column order. Its DAG-NoCurl
    projection initializes phi, with edge- and path-existence repairs by default.
    Hard mode unfreezes phi at the first
    proposed penalty increase. Soft mode holds phi fixed.
    The prior penalties use the same zero-based node pairs as linear.py.
    Soft mode weights them by tau. Hard mode uses an augmented Lagrangian
    with separate multipliers for each prior and checks the pruned graph.
    If return_potentials is true, append the initial and final phi to the result.
    If return_unthresholded is true, append the weights before thresholding.
    W_init optionally warm-starts the weights in directions allowed by phi.
    """
    X = np.asarray(X, dtype=float)
    phi = potential_from_connectivity(reachability_matrix)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != phi.size:
        raise ValueError("X must have samples and one column per node in reachability_matrix")
    if loss_type not in ("l2", "likelihood", "logistic", "poisson"):
        raise ValueError("unknown loss type")
    if not np.isfinite(lambda1) or lambda1 < 0:
        raise ValueError("lambda1 must be finite and nonnegative")
    if op not in ("soft", "hard"):
        raise ValueError("op must be 'soft' or 'hard'")
    if op == "hard" and (
        max_iter < 1 or not np.isfinite(h_tol) or h_tol < 0
        or not np.isfinite(rho_max) or rho_max < 1
    ):
        raise ValueError("Invalid augmented Lagrangian iteration limit, tolerance, or rho limit")
    if loss_type in ("l2", "likelihood"):
        X = X - X.mean(axis=0, keepdims=True)

    prior_knowledge = {} if prior_knowledge is None else prior_knowledge
    exist_edges = prior_knowledge.get("exist_edge_pairs", [])
    exist_paths = prior_knowledge.get("exist_path_pairs", [])
    if repair_order:
        phi = repair_p0(phi, [*exist_edges, *exist_paths])

    # W = S * ReLU(phi[j] - phi[i]) for a symmetric S. Each active
    # direction represents one unordered pair. Tied pairs are always zero.
    gaps = phi[None, :] - phi[:, None]
    active = np.where(gaps > 0)
    scales = gaps[active]
    equality_terms = [
        (_forbid_edges, prior_knowledge.get("forbid_edge_pairs", [])),
        (_forbid_paths, prior_knowledge.get("forbid_path_pairs", [])),
        (_forbid_trek, prior_knowledge.get("forbid_trek_pairs", [])),
    ]
    inequality_terms = [
        (_exist_edges, exist_edges),
        (partial(_exist_trek, sharpness=sharpness),
         prior_knowledge.get("exist_trek_pairs", [])),
    ]
    if compare:
        equality_terms.append((partial(_exist_paths2, w_thres=w_threshold), exist_paths))
    else:
        inequality_terms.append((partial(_exist_paths, sharpness=sharpness), exist_paths))

    def adjacency(weights):
        W = np.zeros_like(gaps)
        W[active] = weights * scales
        return W

    def data_loss(W):
        if loss_type in ("l2", "likelihood"):
            value, gradient = _loss(W, X, loss_type)
        else:
            prediction = X @ W
            if loss_type == "logistic":
                value = np.mean(np.sum(np.logaddexp(0, prediction) - X * prediction, axis=1))
                residual = expit(prediction) - X
            else:
                mean = np.exp(prediction)
                value = np.mean(np.sum(mean - X * prediction, axis=1))
                residual = mean - X
            gradient = X.T @ residual / X.shape[0]

        return value, gradient.reshape(W.shape)

    def prior_violation(W):
        value = 0.0
        gradient = np.zeros_like(W)
        for penalty, pairs in equality_terms:
            if len(pairs):
                values, derivative = penalty(W, pairs, coefficient=np.ones(len(pairs)))
                value += values.sum()
                gradient += derivative.reshape(W.shape)

        for constraint, pairs in inequality_terms:
            if len(pairs):
                residual = epsilon - constraint(W, w_threshold, pairs)
                value += np.maximum(residual, 0.0).sum()
                # Choose the zero subgradient at an exactly satisfied margin.
                coefficient = -np.asarray(residual > 0, dtype=float)
                _, derivative = constraint(W, w_threshold, pairs, coefficient=coefficient)
                gradient += derivative.reshape(W.shape)
        return value, gradient

    # Split signed weights so L1 is linear under the original effective bound.
    l1_weight = np.tile(lambda1 * scales, 2)
    bounds = [(0, limit) for limit in np.tile(5.0 / scales, 2)]
    split_weights = np.zeros(2 * scales.size)
    if W_init is not None:
        W_init = np.asarray(W_init, dtype=float)
        if W_init.shape != gaps.shape or not np.isfinite(W_init).all():
            raise ValueError("W_init must be a finite square matrix matching the columns of X")
        initial_weights = W_init[active]
        if np.any(np.abs(initial_weights) > 5.0):
            raise ValueError("Allowed W_init edges must have absolute weight at most 5")
        theta = initial_weights / scales
        split_weights = np.concatenate((np.maximum(theta, 0.0), np.maximum(-theta, 0.0)))

    def soft_objective(split):
        positive, negative = np.split(split, 2)
        W = adjacency(positive - negative)
        value, gradient = data_loss(W)
        if tau != 0:
            violation, derivative = prior_violation(W)
            value += tau * violation
            gradient += tau * derivative
        value += l1_weight @ split
        active_gradient = gradient[active] * scales
        return value, np.concatenate((active_gradient, -active_gradient)) + l1_weight

    has_priors = any(len(pairs) for pairs in prior_knowledge.values())
    if op == "hard" and has_priors:
        from prior_notears.utils import evaluate_prior_knowledge

        rho_e = rho_i = 1.0
        previous_e = previous_i = np.inf
        equalities = [(term, pairs) for term, pairs in equality_terms if len(pairs)]
        inequalities = [(term, pairs) for term, pairs in inequality_terms if len(pairs)]
        alpha = np.zeros(sum(len(pairs) for _, pairs in equalities))
        beta = np.zeros(sum(len(pairs) for _, pairs in inequalities))

        def residuals(W):
            c_e = np.concatenate([term(W, pairs) for term, pairs in equalities]) if equalities else np.empty(0)
            c_i = np.concatenate([
                epsilon - term(W, w_threshold, pairs) for term, pairs in inequalities
            ]) if inequalities else np.empty(0)
            return c_e, c_i

        def augmented_prior(W):
            c_e, c_i = residuals(W)
            active_i = np.maximum(beta + rho_i * c_i, 0.0)
            value = alpha @ c_e + 0.5 * rho_e * (c_e @ c_e)
            value += ((active_i - beta) @ (active_i + beta)) / (2.0 * rho_i)
            gradient = np.zeros(W.size)
            offset = 0
            coefficients_e = alpha + rho_e * c_e
            for term, pairs in equalities:
                end = offset + len(pairs)
                _, derivative = term(W, pairs, coefficient=coefficients_e[offset:end])
                gradient += derivative
                offset = end
            offset = 0
            for term, pairs in inequalities:
                end = offset + len(pairs)
                _, derivative = term(W, w_threshold, pairs, coefficient=-active_i[offset:end])
                gradient += derivative
                offset = end
            return value, gradient.reshape(W.shape)

        def violation(c_e, c_i):
            e = np.abs(c_e)
            i = np.maximum(c_i, 0.0)
            return np.linalg.norm(e), np.linalg.norm(i), e.max(initial=0.0), i.max(initial=0.0)

        joint_parameters = None
        pairs = np.triu_indices(phi.size, k=1)
        joint_bounds = [(0, None)] * (2 * len(pairs[0])) + [(None, None)] * (phi.size - 1)

        def hard_objective(split):
            positive, negative = np.split(split, 2)
            W = adjacency(positive - negative)
            value, gradient = data_loss(W)
            penalty, derivative = augmented_prior(W)
            value += penalty + l1_weight @ split
            gradient += derivative
            active_gradient = gradient[active] * scales
            return value, np.concatenate((active_gradient, -active_gradient)) + l1_weight

        def joint_objective(parameters):
            W, l1_norm = _joint_adjacency(parameters, pairs, phi.size)
            value, gradient = data_loss(W)
            penalty, derivative = augmented_prior(W)
            value += penalty + lambda1 * l1_norm
            gradient += derivative
            return value, _joint_adjacency(parameters, pairs, phi.size, gradient, lambda1)

        _, _, max_e, max_i = violation(*residuals(adjacency(np.zeros(scales.size))))
        converged = not scales.size and max(max_e, max_i) <= h_tol
        if scales.size:
            for outer_iter in range(max_iter):
                inner_attempt = 0
                while True:
                    inner_attempt += 1
                    if joint_parameters is None:
                        sol = _minimize_finite(hard_objective, split_weights, bounds)
                        positive, negative = np.split(sol.x, 2)
                        W = adjacency(positive - negative)
                    else:
                        sol = _minimize_finite(joint_objective, joint_parameters, joint_bounds)
                        joint_parameters = sol.x
                        W, _ = _joint_adjacency(joint_parameters, pairs, phi.size)
                    c_e, c_i = residuals(W)
                    print(
                        f"NoCurl Hard [{loss_type}] stage={outer_iter + 1} "
                        f"attempt={inner_attempt} joint_order={joint_parameters is not None} "
                        f"success={bool(sol.success)} rho_e={rho_e:.1e} rho_i={rho_i:.1e}",
                        flush=True,
                    )
                    print("equality constraints:", np.array2string(c_e, threshold=c_e.size), flush=True)
                    print("inequality constraints:", np.array2string(c_i, threshold=c_i.size), flush=True)
                    norm_e, norm_i, max_e, max_i = violation(c_e, c_i)
                    increase_e = max_e > h_tol and norm_e > 0.25 * previous_e and rho_e < rho_max
                    increase_i = max_i > h_tol and norm_i > 0.25 * previous_i and rho_i < rho_max
                    if not (increase_e or increase_i):
                        break
                    if joint_parameters is None:
                        # Keep the penalties and multipliers for the first joint solve.
                        split_by_pair = []
                        for weights in (positive, negative):
                            directed = np.zeros_like(gaps)
                            directed[active] = weights
                            split_by_pair.append((directed + directed.T)[pairs])
                        joint_parameters = np.concatenate((*split_by_pair, phi[:-1]))
                        print(f"Unfreezing phi before penalty increase (rho_e={rho_e:g}, rho_i={rho_i:g})",
                              flush=True)
                        continue
                    if increase_e:
                        rho_e = min(10 * rho_e, rho_max)
                    if increase_i:
                        rho_i = min(10 * rho_i, rho_max)
                if joint_parameters is None:
                    split_weights = sol.x
                if max(max_e, max_i) <= h_tol:
                    converged = bool(sol.success)
                    break
                previous_e, previous_i = norm_e, norm_i
                alpha += rho_e * c_e
                beta = np.maximum(beta + rho_i * c_i, 0.0)

        if joint_parameters is None:
            positive, negative = np.split(split_weights, 2)
            W = adjacency(positive - negative)
        else:
            W, _ = _joint_adjacency(joint_parameters, pairs, phi.size)
        unthresholded = (W.copy(),) if return_unthresholded else ()
        W[np.abs(W) < w_threshold] = 0
        satisfied, _ = evaluate_prior_knowledge(W, prior_knowledge)
        total_priors = sum(len(pairs) for pairs in prior_knowledge.values())
        success = converged and satisfied == total_priors
        if return_potentials:
            final_phi = phi.copy()
            if joint_parameters is not None:
                final_phi[:-1] = joint_parameters[-(phi.size - 1):]
            return (W, success, phi, final_phi) + unthresholded
        return (W, success) + unthresholded

    converged = True
    if split_weights.size:
        sol = _minimize_finite(soft_objective, split_weights, bounds)
        split_weights, converged = sol.x, bool(sol.success)
    else:
        value, gradient = soft_objective(split_weights)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Non-finite soft objective or gradient")
    positive, negative = np.split(split_weights, 2)
    W = adjacency(positive - negative)
    unthresholded = (W.copy(),) if return_unthresholded else ()
    W[np.abs(W) < w_threshold] = 0
    if return_potentials:
        return (W, converged, phi, phi.copy()) + unthresholded
    return (W, converged) + unthresholded


def _break_potential_ties(potential, weights, decimals=9):
    """Order exactly tied potentials by net incoming |weight|.

    Same rule as nonlinear_nocurl: the offset stays below half of the
    smallest gap between distinct potentials, so untied nodes keep their order.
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
    """Encode an order as ranks 0..d-1 (only the order of p is used)."""
    order = np.argsort(potential, kind="stable")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(len(order), dtype=float)
    return ranks


def initial_order(W_init, w_threshold, required_order):
    """Fixed NoCurl order from an unthresholded initialization.

    The thresholded reachability gives the primary potential (DAG-NoCurl BPR),
    the unthresholded weights only order tied nodes, repair_p0 enforces the
    required (i before j) pairs with the fewest reversals, and the result is
    encoded as ranks.
    """
    import networkx as nx

    W_init = np.asarray(W_init, dtype=float)
    d = W_init.shape[0]
    graph = nx.from_numpy_array(np.abs(W_init) >= w_threshold, create_using=nx.DiGraph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    closure = nx.transitive_closure(graph, reflexive=None)
    reachability = nx.to_numpy_array(closure, nodelist=range(d), dtype=int)
    p_original = potential_from_connectivity(reachability)
    p_tiebroken = _break_potential_ties(p_original, W_init)
    p_repaired = repair_p0(p_tiebroken, required_order)
    return {
        "reachability_matrix": reachability,
        "p_init_original": p_original,
        "p_init_tiebroken": p_tiebroken,
        "p_init_repaired": p_repaired,
        "p_init": _rank_potentials(p_repaired),
    }


def notears_linear_fixed_order(
    X, W_init, lambda1, loss_type, tau, prior_knowledge=None,
    w_threshold=0.3, sharpness=50.0, epsilon=1e-1, compare=False,
    op="hard", max_iter=100, h_tol=1e-8, rho_max=1e16, weight_bound=5.0,
    *, return_initialization=False, return_unthresholded=False,
):
    """NoCurl with a fixed order, matching nonlinear_nocurl.

    The order p comes from initial_order(W_init). Edge i -> j is free iff
    p[j] > p[i] (a binary mask, no gap scaling), so every estimate is a DAG.
    The free weights start at W_init. Exist-path constraints use the nofloor
    softplus. Hard mode enforces the priors with an augmented Lagrangian.
    """
    X = np.asarray(X, dtype=float)
    W_init = np.asarray(W_init, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a nonempty sample-by-node matrix")
    d = X.shape[1]
    if W_init.shape != (d, d) or not np.isfinite(W_init).all():
        raise ValueError("W_init must be a finite (d, d) matrix")
    if loss_type not in ("l2", "likelihood", "logistic", "poisson"):
        raise ValueError("unknown loss type")
    if not np.isfinite(lambda1) or lambda1 < 0:
        raise ValueError("lambda1 must be finite and nonnegative")
    if op not in ("soft", "hard"):
        raise ValueError("op must be 'soft' or 'hard'")
    if op == "hard" and (
        max_iter < 1 or not np.isfinite(h_tol) or h_tol < 0
        or not np.isfinite(rho_max) or rho_max < 1
    ):
        raise ValueError("Invalid augmented Lagrangian iteration limit, tolerance, or rho limit")
    if loss_type in ("l2", "likelihood"):
        X = X - X.mean(axis=0, keepdims=True)

    prior_knowledge = {} if prior_knowledge is None else prior_knowledge
    exist_edges = prior_knowledge.get("exist_edge_pairs", [])
    exist_paths = prior_knowledge.get("exist_path_pairs", [])
    initialization = initial_order(W_init, w_threshold, [*exist_edges, *exist_paths])
    phi = initialization["p_init"]
    active = np.nonzero(phi[None, :] > phi[:, None])
    n_active = active[0].size

    equality_terms = [
        (_forbid_edges, prior_knowledge.get("forbid_edge_pairs", [])),
        (_forbid_paths, prior_knowledge.get("forbid_path_pairs", [])),
        (_forbid_trek, prior_knowledge.get("forbid_trek_pairs", [])),
    ]
    inequality_terms = [
        (_exist_edges, exist_edges),
        (partial(_exist_trek, sharpness=sharpness),
         prior_knowledge.get("exist_trek_pairs", [])),
    ]
    if compare:
        equality_terms.append((partial(_exist_paths2, w_thres=w_threshold), exist_paths))
    else:
        inequality_terms.append(
            (partial(_exist_paths, sharpness=sharpness, nofloor=True), exist_paths)
        )

    def adjacency(split):
        positive, negative = np.split(split, 2)
        W = np.zeros((d, d))
        W[active] = positive - negative
        return W

    def data_loss(W):
        if loss_type in ("l2", "likelihood"):
            value, gradient = _loss(W, X, loss_type)
        else:
            prediction = X @ W
            if loss_type == "logistic":
                value = np.mean(np.sum(np.logaddexp(0, prediction) - X * prediction, axis=1))
                residual = expit(prediction) - X
            else:
                mean = np.exp(prediction)
                value = np.mean(np.sum(mean - X * prediction, axis=1))
                residual = mean - X
            gradient = X.T @ residual / X.shape[0]
        return value, gradient.reshape(W.shape)

    l1_weight = np.full(2 * n_active, float(lambda1))
    bounds = [(0, weight_bound)] * (2 * n_active)
    theta = np.clip(W_init[active], -weight_bound, weight_bound)
    split_weights = np.concatenate((np.maximum(theta, 0.0), np.maximum(-theta, 0.0)))

    def split_gradient(gradient):
        active_gradient = gradient[active]
        return np.concatenate((active_gradient, -active_gradient)) + l1_weight

    def prior_violation(W):
        value = 0.0
        gradient = np.zeros_like(W)
        for penalty, pairs in equality_terms:
            if len(pairs):
                values, derivative = penalty(W, pairs, coefficient=np.ones(len(pairs)))
                value += values.sum()
                gradient += derivative.reshape(W.shape)
        for constraint, pairs in inequality_terms:
            if len(pairs):
                residual = epsilon - constraint(W, w_threshold, pairs)
                value += np.maximum(residual, 0.0).sum()
                coefficient = -np.asarray(residual > 0, dtype=float)
                _, derivative = constraint(W, w_threshold, pairs, coefficient=coefficient)
                gradient += derivative.reshape(W.shape)
        return value, gradient

    equalities = [(term, pairs) for term, pairs in equality_terms if len(pairs)]
    inequalities = [(term, pairs) for term, pairs in inequality_terms if len(pairs)]

    def residuals(W):
        c_e = np.concatenate([term(W, pairs) for term, pairs in equalities]) if equalities else np.empty(0)
        c_i = np.concatenate([
            epsilon - term(W, w_threshold, pairs) for term, pairs in inequalities
        ]) if inequalities else np.empty(0)
        return c_e, c_i

    def finish(W, success):
        unthresholded = W.copy()
        W[np.abs(W) < w_threshold] = 0
        result = (W, success)
        if return_initialization:
            c_e, c_i = residuals(unthresholded)
            info = dict(initialization)
            info.update({
                "equality_constraint_residuals": c_e,
                "inequality_constraint_residuals": c_i,
                "continuous_priors_satisfied": np.asarray(
                    np.count_nonzero(np.abs(c_e) <= h_tol) + np.count_nonzero(c_i <= h_tol)
                ),
                "continuous_priors_total": np.asarray(c_e.size + c_i.size),
            })
            result += (info,)
        if return_unthresholded:
            result += (unthresholded,)
        return result

    has_priors = any(len(pairs) for pairs in prior_knowledge.values())
    if op == "soft" or not has_priors:
        def soft_objective(split):
            W = adjacency(split)
            value, gradient = data_loss(W)
            if tau != 0:
                violation, derivative = prior_violation(W)
                value += tau * violation
                gradient += tau * derivative
            return value + l1_weight @ split, split_gradient(gradient)

        converged = True
        if n_active:
            sol = _minimize_finite(soft_objective, split_weights, bounds)
            split_weights, converged = sol.x, bool(sol.success)
        return finish(adjacency(split_weights), converged)

    from prior_notears.utils import evaluate_prior_knowledge

    rho_e = rho_i = 1.0
    previous_e = previous_i = np.inf
    alpha = np.zeros(sum(len(pairs) for _, pairs in equalities))
    beta = np.zeros(sum(len(pairs) for _, pairs in inequalities))

    def augmented_prior(W):
        c_e, c_i = residuals(W)
        active_i = np.maximum(beta + rho_i * c_i, 0.0)
        value = alpha @ c_e + 0.5 * rho_e * (c_e @ c_e)
        value += ((active_i - beta) @ (active_i + beta)) / (2.0 * rho_i)
        gradient = np.zeros(W.size)
        offset = 0
        coefficients_e = alpha + rho_e * c_e
        for term, pairs in equalities:
            end = offset + len(pairs)
            _, derivative = term(W, pairs, coefficient=coefficients_e[offset:end])
            gradient += derivative
            offset = end
        offset = 0
        for term, pairs in inequalities:
            end = offset + len(pairs)
            _, derivative = term(W, w_threshold, pairs, coefficient=-active_i[offset:end])
            gradient += derivative
            offset = end
        return value, gradient.reshape(W.shape)

    def violation(c_e, c_i):
        e = np.abs(c_e)
        i = np.maximum(c_i, 0.0)
        return np.linalg.norm(e), np.linalg.norm(i), e.max(initial=0.0), i.max(initial=0.0)

    def hard_objective(split):
        W = adjacency(split)
        value, gradient = data_loss(W)
        penalty, derivative = augmented_prior(W)
        value += penalty + l1_weight @ split
        gradient += derivative
        return value, split_gradient(gradient)

    _, _, max_e, max_i = violation(*residuals(adjacency(split_weights)))
    converged = not n_active and max(max_e, max_i) <= h_tol
    if n_active:
        for outer_iter in range(max_iter):
            inner_attempt = 0
            while True:
                inner_attempt += 1
                sol = _minimize_finite(hard_objective, split_weights, bounds)
                c_e, c_i = residuals(adjacency(sol.x))
                print(
                    f"NoCurl Hard [{loss_type}] stage={outer_iter + 1} "
                    f"attempt={inner_attempt} success={bool(sol.success)} "
                    f"rho_e={rho_e:.1e} rho_i={rho_i:.1e}",
                    flush=True,
                )
                norm_e, norm_i, max_e, max_i = violation(c_e, c_i)
                increase_e = max_e > h_tol and norm_e > 0.25 * previous_e and rho_e < rho_max
                increase_i = max_i > h_tol and norm_i > 0.25 * previous_i and rho_i < rho_max
                if not (increase_e or increase_i):
                    break
                if increase_e:
                    rho_e = min(10 * rho_e, rho_max)
                if increase_i:
                    rho_i = min(10 * rho_i, rho_max)
            split_weights = sol.x
            if max(max_e, max_i) <= h_tol:
                converged = bool(sol.success)
                break
            previous_e, previous_i = norm_e, norm_i
            alpha += rho_e * c_e
            beta = np.maximum(beta + rho_i * c_i, 0.0)

    W = adjacency(split_weights)
    W_thresholded = W.copy()
    W_thresholded[np.abs(W_thresholded) < w_threshold] = 0
    satisfied, _ = evaluate_prior_knowledge(W_thresholded, prior_knowledge)
    total_priors = sum(len(pairs) for pairs in prior_knowledge.values())
    return finish(W, converged and satisfied == total_priors)


def _h(W):
    """Evaluate value and gradient of acyclicity constraint."""
    d = W.shape[0]
    E = slin.expm(W * W)  # (Zheng et al. 2018)
    h = np.trace(E) - d
    G_h = E.T * W * 2
    return h, G_h


def evaluate_prior_values(W, prior_knowledge, w_threshold, compare = False,
                          nofloor=False):
    constraint_values = {}

    forbid_functions = {
        "forbid_edge_pairs": _forbid_edges,
        "forbid_path_pairs": _forbid_paths,
        "forbid_trek_pairs": _forbid_trek,
    }

    exist_functions = {
        "exist_edge_pairs": _exist_edges,
        "exist_path_pairs": _exist_paths if not compare else _exist_paths2,
        "exist_trek_pairs": _exist_trek,
    }

    for prior_key, pairs in prior_knowledge.items():
        if not pairs:
            constraint_values[prior_key] = []
            continue

        if prior_key in forbid_functions:
            constraint_function = forbid_functions[prior_key]

            # Call with one pair at a time because forbidden functions
            # otherwise return the mean over all supplied pairs.
            values = [
                float(constraint_function(W, [pair])[0])
                for pair in pairs
            ]

        elif compare and prior_key == "exist_path_pairs":
            values = [
                _exist_paths2(W, [pair], w_thres=w_threshold)[0]
                for pair in pairs
            ]

        elif prior_key in exist_functions:
            options = {"nofloor": True} if nofloor and prior_key == "exist_path_pairs" else {}
            values = exist_functions[prior_key](
                W,
                w_threshold,
                pairs,
                **options,
            )

            values = np.asarray(values).reshape(-1).tolist()

        else:
            raise ValueError(
                f"Unknown prior-knowledge key: {prior_key}"
            )

        constraint_values[prior_key] = values

    return constraint_values


def result_filename(prior_type, graph_type, edge_factor, num_nodes, noise,
                    prior_rate, epsilon, seed, tau, lambda1, compare):
    """Build the filename used by the NoCurl experiment runners."""
    margin = 10 if compare else epsilon
    mode = "compare_" if compare else ""
    return (
        f"linear_nocurl_init_from_linear_hard_{prior_type}_{graph_type}{edge_factor}"
        f"_d{num_nodes}_{noise}_rate{prior_rate}_epsilon{margin}_seed{seed}_tau{tau}"
        f"_{mode}soft_hard_lambda1{lambda1}_joint_order_repair.json"
    )



def fixed_order_result_filename(prior_type, graph_type, edge_factor, num_nodes, noise,
                                prior_rate, epsilon, seed, tau, lambda1, compare):
    """Filename for the fixed-order NoCurl Hard runs (run_linear_nocurl.sh)."""
    margin = 10 if compare else epsilon
    mode = "compare_" if compare else ""
    return (
        f"linear_nocurl_{prior_type}_{graph_type}{edge_factor}"
        f"_d{num_nodes}_{noise}_rate{prior_rate}_epsilon{margin}_seed{seed}_tau{tau}"
        f"_{mode}hard_lambda1{lambda1}_order_init_fixed_p.json"
    )


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    import time

    from sklearn.preprocessing import StandardScaler

    from Varsortability.src.varsortability import varsortability
    from prior_notears import utils
    from prior_notears.linear_order_init import fit_order_initialization

    parser = argparse.ArgumentParser(prog='linear NoCurl with prior knowledge',)

    parser.add_argument('-s', '--seed', dest='s',  default=0, type=int)
    parser.add_argument('-d', '--num_nodes', dest='d', default=10, type=int)
    parser.add_argument('-e', '--num_edges_per_node', dest='e', default=1, type=int)
    parser.add_argument('-g', '--graph_type', dest='g', default="ER", type=str)
    parser.add_argument('-n', '--noise', dest='n', default="gauss", type=str)
    parser.add_argument('-p', '--prior_type', dest='p', default="mix", type=str)
    parser.add_argument('-r', '--prior_rate', dest='r', default=0.25, type=float)
    parser.add_argument('-t', '--w_threshold', dest='t', default=0.3, type=float)
    parser.add_argument('-ep', '--epsilon', dest='ep', default=1e-1, type=float)
    parser.add_argument('-c', '--compare', dest='c', action='store_true', default=False)
    parser.add_argument('-tau', '--tau', dest='tau', default=1.0, type=float)
    parser.add_argument("--lambda1", type=float, default=0.1,
                        help="L1 penalty for initialization and the NoCurl fit")
    args = parser.parse_args()
    if not np.isfinite(args.lambda1) or args.lambda1 < 0:
        parser.error("--lambda1 must be finite and nonnegative")

    utils.set_random_seed(args.s)
    n, d, s0, graph_type, sem_type = 2000, args.d, args.e*args.d, args.g, args.n
    B_true = utils.simulate_dag(d, s0, graph_type)
    print(f"Run: seed={args.s} d={d} graph={graph_type} edges={s0} tau={args.tau} lambda1={args.lambda1}", flush=True)
    W_true = utils.simulate_parameter(B_true)
    filename = fixed_order_result_filename(
        args.p, graph_type, args.e, d, sem_type, args.r, args.ep,
        args.s, args.tau, args.lambda1, args.c,
    )

    X = utils.simulate_linear_sem(W_true, n, sem_type)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    varsortability_score = varsortability(X_std, W_true)
    correct_priors = utils.generate_prior_knowledge(
        B_true, prior_rate=args.r, prior_type=args.p, random_state=args.s,
    )
    print("Fully perfect prior counts:",
          {key: len(pairs) for key, pairs in correct_priors.items()}, flush=True)

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / f"linear_nocurl_{args.p}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    evaluation_status = {}
    results = {
        "B_true": B_true.tolist(),
        "W_true": W_true.tolist(),
        "X": X.tolist(),
        "X_std": X_std.tolist(),
        "varsortability_score": varsortability_score,
        "prior_knowledge_perfect_l2": correct_priors,
        "evaluation_status": evaluation_status,
        "lambda1": args.lambda1,
        "epsilon": args.ep,
        "w_threshold": args.t,
        "order_initialization": "linear_order_init",
        "potential_optimization": "fixed",
        "edge_parameterization": "binary_order_mask",
    }

    # Same no-inverse initialization as the soft baseline (linear_order_init).
    start_time = time.perf_counter()
    W_init, init_success = fit_order_initialization(
        X_std, args.lambda1, "l2", correct_priors.get("exist_path_pairs", []),
    )
    results["W_init_unthresholded"] = W_init.tolist()
    results["W_init_success"] = bool(init_success)

    label = "prior_perfect_l2_hard"
    print(f">>> Evaluation [{label}] <<<", flush=True)
    W_est, success, initialization, W_unthresholded = notears_linear_fixed_order(
        X_std, W_init, lambda1=args.lambda1, loss_type="l2", tau=args.tau,
        prior_knowledge=correct_priors, w_threshold=args.t, epsilon=args.ep,
        compare=args.c, op="hard", return_initialization=True,
        return_unthresholded=True,
    )
    results[f"running_time_{label}"] = time.perf_counter() - start_time
    results.update({key: np.asarray(value).tolist() for key, value in initialization.items()})
    results["p_final"] = initialization["p_init"].tolist()
    results[f"W_est_unthresholded_{label}"] = W_unthresholded.tolist()
    results[f"W_est_{label}"] = W_est.tolist()
    results[f"sol_success_{label}"] = bool(success)
    results[f"h_est_{label}"] = float(_h(W_est)[0])
    results[f"loss_{label}"] = float(_loss(W_est, X_std, "l2")[0])
    results[f"constraint_values_{label}"] = evaluate_prior_values(
        W_est, correct_priors, args.t, args.c, nofloor=True,
    )
    satisfied, percentage = utils.evaluate_prior_knowledge(W_est, correct_priors)
    results[f"satisfied_{label}"] = satisfied
    results[f"satisfied_percentage_{label}"] = percentage
    try:
        if not utils.is_dag(W_est):
            raise ValueError("Estimated graph contains a directed cycle")
        results[f"acc_{label}"] = utils.count_accuracy(B_true, W_est != 0)
    except Exception as exc:
        evaluation_status[label] = {
            "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
        }
        print(f"Evaluation failed: {exc}")
    else:
        evaluation_status[label] = {"status": "completed"}

    with output_path.open("w") as file:
        json.dump(results, file, indent=4)

    metrics = results.get(f"acc_{label}")
    if isinstance(metrics, dict):
        print(
            f"Result [{label}]: F1={metrics['f1']:.4f} "
            f"SHD={metrics['shd']} satisfaction={percentage:.1f}%",
            flush=True,
        )
    print(f"Results saved to: {output_path}")

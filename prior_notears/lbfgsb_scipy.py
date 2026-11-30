import torch
import numpy as np
import scipy.optimize as sopt


class LBFGSBScipy(torch.optim.Optimizer):
    """Wrap L-BFGS-B algorithm, using scipy routines.
    
    Courtesy: Arthur Mensch's gist
    https://gist.github.com/arthurmensch/c55ac413868550f89225a0b9212aa4cd
    """

    def __init__(self, params):
        defaults = dict()
        super(LBFGSBScipy, self).__init__(params, defaults)

        if len(self.param_groups) != 1:
            raise ValueError("LBFGSBScipy doesn't support per-parameter options"
                             " (parameter groups)")

        self._params = self.param_groups[0]['params']
        self._numel = sum([p.numel() for p in self._params])

    def _gather_flat_grad(self):
        views = []
        for p in self._params:
            if p.grad is None:
                view = p.data.new(p.data.numel()).zero_()
            elif p.grad.data.is_sparse:
                view = p.grad.data.to_dense().view(-1)
            else:
                view = p.grad.data.view(-1)
            views.append(view)
        return torch.cat(views, 0)

    def _gather_flat_bounds(self):
        bounds = []
        for p in self._params:
            if hasattr(p, 'bounds'):
                b = p.bounds
            else:
                b = [(None, None)] * p.numel()
            bounds += b
        return bounds

    def _gather_flat_params(self):
        views = []
        for p in self._params:
            if p.data.is_sparse:
                view = p.data.to_dense().view(-1)
            else:
                view = p.data.view(-1)
            views.append(view)
        return torch.cat(views, 0)

    def _distribute_flat_params(self, params):
        offset = 0
        for p in self._params:
            numel = p.numel()
            # view as to avoid deprecated pointwise semantics
            p.data = params[offset:offset + numel].view_as(p.data)
            offset += numel
        assert offset == self._numel

    def step(self, closure, *, finite_retry=False):
        """Performs a single optimization step.

        Arguments:
            closure (callable): A closure that reevaluates the model
                and returns the loss.
        """
        assert len(self.param_groups) == 1

        def wrapped_closure(flat_params):
            """closure must call zero_grad() and backward()"""
            flat_params = torch.from_numpy(flat_params)
            flat_params = flat_params.to(torch.get_default_dtype())
            self._distribute_flat_params(flat_params)
            loss = closure()
            loss = loss.item()
            flat_grad = self._gather_flat_grad().cpu().detach().numpy()
            return loss, flat_grad.astype('float64')

        initial_params = self._gather_flat_params()
        initial_params = initial_params.cpu().detach().numpy()

        bounds = self._gather_flat_bounds()

        if finite_retry:
            sol = _minimize_finite(wrapped_closure, initial_params, bounds)
        else:
            sol = sopt.minimize(wrapped_closure, initial_params, method='L-BFGS-B',
                                jac=True, bounds=bounds)

        final_params = torch.from_numpy(sol.x)
        final_params = final_params.to(torch.get_default_dtype())
        self._distribute_flat_params(final_params)
        return sol


def _minimize_finite(fun, initial_params, bounds):
    """Retry non-finite trial points without changing the original bounds."""
    lower, upper = np.asarray([
        (-np.inf if lo is None else lo, np.inf if hi is None else hi)
        for lo, hi in bounds
    ]).T
    center = np.clip(initial_params.astype(float), lower, upper)

    def checked_fun(params):
        if not np.isfinite(params).all():
            raise FloatingPointError("Non-finite trial parameters")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            value, gradient = fun(params)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("Non-finite objective or gradient")
        return value, gradient

    center_value, _ = checked_fun(center)
    retries = 0
    gtol = 1e-5
    for restart in range(33):
        trial_bounds = bounds
        radius = max(1.0, np.max(np.abs(center)))
        for attempt in range(17):
            try:
                sol = sopt.minimize(
                    checked_fun, center, method="L-BFGS-B", jac=True, bounds=trial_bounds,
                    options={"gtol": gtol, "maxls": 100, "ftol": 1e-15} if retries else None,
                )
                sol.fun, sol.jac = checked_fun(sol.x)
                break
            except FloatingPointError as exc:
                if attempt == 16:
                    raise FloatingPointError("Unable to find a finite L-BFGS-B solve") from exc
                retries += 1
                trial_bounds = list(zip(np.maximum(lower, center - radius),
                                        np.minimum(upper, center + radius)))
                radius *= 0.5

        projected = sol.x - np.clip(sol.x - sol.jac, lower, upper)
        sol.overflow_retries = retries
        if not retries:
            return sol
        if np.max(np.abs(projected)) <= gtol:
            sol.success = True
            sol.status = 0
            sol.message = "Converged under the original bounds"
            return sol
        if sol.fun >= center_value or restart == 32:
            sol.success = False
            sol.status = 1
            sol.message = "Stopped before convergence under the original bounds"
            return sol
        center = sol.x.copy()
        center_value = sol.fun


def main():
    import torch.nn as nn
    # torch.set_default_dtype(torch.double)

    n, d, out, j = 10000, 3000, 10, 0
    input = torch.randn(n, d)
    w_true = torch.rand(d, out)
    w_true[j, :] = 0
    target = torch.matmul(input, w_true)
    linear = nn.Linear(d, out)
    linear.weight.bounds = [(0, None)] * d * out  # hack
    for m in range(out):
        linear.weight.bounds[m * d + j] = (0, 0)
    criterion = nn.MSELoss()
    optimizer = LBFGSBScipy(linear.parameters())
    print(list(linear.parameters()))

    def closure():
        optimizer.zero_grad()
        output = linear(input)
        loss = criterion(output, target)
        print('loss:', loss.item())
        loss.backward()
        return loss
    optimizer.step(closure)
    print(list(linear.parameters()))
    print(w_true.t())


if __name__ == '__main__':
    main()


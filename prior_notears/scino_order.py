"""Use the official SciNO model with path-constrained leaf selection."""

from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import numpy as np
import torch
from torch.func import jacrev, vmap

from prior_notears.score_order import eligible_leaf_indices


def _candidate_diagonal(model, samples, step, candidates, batch_size):
    time = samples.new_full((1,), step)

    def score(x):
        return model(x, time)[:, candidates]

    # Upstream adds the residue under no_grad, so it does not contribute
    # to the Jacobian used by leaf selection.
    diagonal = []
    for batch in samples.split(batch_size):
        jacobian = vmap(jacrev(score))(batch.unsqueeze(1))
        candidate_jacobian = jacobian[:, 0, :, 0, :][:, :, candidates]
        diagonal.append(candidate_jacobian.diagonal(dim1=1, dim2=2).detach())
    return torch.cat(diagonal)


def _load(root, filename):
    path = root / "src" / f"{filename}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected official SciNO source at {path}. Set --scino-root.")
    spec = spec_from_file_location(f"_official_scino_{filename}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def estimate_scino_order(X, paths, *, root, seed, device, epochs,
                         ordering_samples, eval_batch_size):
    """Train SciNO on this dataset and return an order respecting path precedence."""
    architecture = _load(root, "scino")
    diffusion = _load(root, "sde")
    ordering = _load(root, "ordering")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = torch.as_tensor(X, dtype=torch.float32, device=device)
    d = data.shape[1]
    # Match the official synthetic n30 architecture and diffusion schedule.
    config = SimpleNamespace(
        model=SimpleNamespace(beta_0=0.0001, beta_1=0.02, T=1),
    )
    sde = diffusion.VPSDE(config)
    model = architecture.SciNO(d, n_fourier_layers=10, bias=False, norm_type="batch")
    model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    split = len(data) - max(1, len(data) // 5)
    train, validation = data[:split], data[split:]
    if len(train) < 2:
        raise ValueError("SciNO requires at least two training rows and one validation row")

    def loss(batch):
        time = torch.rand(len(batch), device=device, dtype=torch.float32) * 0.5
        noisy = sde.forward(batch, time)
        return (model(noisy, time) - noisy.noise).square().sum(dim=1).mean()

    best_loss = float("inf")
    best_state = None
    batch_size = min(1000, len(train))
    for epoch in range(epochs):
        model.train()
        for batch in train.split(batch_size):
            if len(batch) < batch_size:
                break
            optimizer.zero_grad(set_to_none=True)
            loss(batch).backward()
            optimizer.step()
        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_loss = float(loss(validation))
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if (epoch + 1) % 100 == 0:
            print(f"SciNO training epoch {epoch + 1}/{epochs}", flush=True)
    if best_state is None:
        raise FloatingPointError("SciNO training produced no finite validation loss")
    model.load_state_dict(best_state)
    model.eval()
    del best_state, optimizer

    active = list(range(d))
    leaves = []
    print(f"SciNO ordering: {d - 1} leaf-selection rounds", flush=True)
    while len(active) > 1:
        candidates = eligible_leaf_indices(active, paths)
        sample = data[rng.choice(len(data), size=min(ordering_samples, len(data)), replace=False)]
        if len(candidates) == 1:
            leaf = candidates[0]
        else:
            masked = ordering.get_masked(sample, active, device)
            candidate_nodes = [active[index] for index in candidates]
            votes = []
            for step in np.linspace(0.0, 0.1, 4):
                diagonal = _candidate_diagonal(model, masked, step, candidate_nodes, eval_batch_size)
                variances = diagonal.var(dim=0, unbiased=False).cpu().numpy()
                if not np.isfinite(variances).all():
                    raise FloatingPointError("Non-finite SciNO leaf scores")
                votes.append(candidates[int(variances.argmin())])
            leaf = Counter(votes).most_common(1)[0][0]
        leaves.append(active.pop(leaf))
        print(f"SciNO ordering round {len(leaves)}/{d - 1}; leaf={leaves[-1]}", flush=True)
    return active + leaves[::-1]

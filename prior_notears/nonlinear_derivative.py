"""Differentiable input sensitivities of a NOTEARS MLP."""

import math
import os

import torch

# Number of samples used to estimate the RMS input derivatives (edge weights)
# and the derivative L1 penalty. The data loss always uses every sample.
# A fixed, seeded subset keeps the objective deterministic for L-BFGS-B and
# identical across methods. Set DERIVATIVE_SAMPLES=0 to use all samples.
DERIVATIVE_SAMPLES = int(os.environ.get("DERIVATIVE_SAMPLES", "512"))
_SUBSET_SEED = 0
_subset_cache = {}


def derivative_subset(num_samples):
    """Return the fixed sample indices used for derivatives, or None for all."""
    if DERIVATIVE_SAMPLES <= 0 or num_samples <= DERIVATIVE_SAMPLES:
        return None
    if num_samples not in _subset_cache:
        generator = torch.Generator().manual_seed(_SUBSET_SEED)
        index = torch.randperm(num_samples, generator=generator)[:DERIVATIVE_SAMPLES]
        _subset_cache[num_samples] = index.sort().values
    return _subset_cache[num_samples]


def predict_and_derivative_adjacency(model, data, *, return_derivative_l1=False):
    """Return predictions, RMS edge weights, and optionally the DCE L1 penalty.

    Predictions use all samples; derivatives use derivative_subset(n).
    """
    d, width = model.dims[:2]
    values = (model.fc1_pos(data) - model.fc1_neg(data)).reshape(-1, d, width)
    activations = []
    for layer in model.fc2:
        activation = torch.sigmoid(values)
        activations.append(activation)
        values = layer(activation)

    index = derivative_subset(len(data))
    if index is not None:
        activations = [activation[index] for activation in activations]
    sensitivity = torch.ones(
        (len(activations[0]), d, values.shape[-1]), dtype=values.dtype, device=values.device
    )
    for layer, activation in zip(reversed(model.fc2), reversed(activations)):
        sensitivity = torch.einsum("njk,jhk->njh", sensitivity, layer.weight)
        sensitivity = sensitivity * activation * (1 - activation)

    signed = (model.fc1_pos.weight - model.fc1_neg.weight).reshape(d, width, d)
    derivatives = torch.einsum("njh,jhi->nij", sensitivity, signed)
    weights = torch.linalg.vector_norm(derivatives, dim=0) / math.sqrt(len(derivatives))
    if return_derivative_l1:
        return values.squeeze(-1), weights, derivatives.abs().mean(dim=0).sum()
    return values.squeeze(-1), weights

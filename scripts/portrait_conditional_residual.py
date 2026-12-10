"""Fit competing clear-image residuals to observable blur features."""

from itertools import product

import numpy as np


def fit_residual_heads(features, alternatives, axis_count=3, rounds=12, penalty=18.0):
    """Return a shared ridge fit and paired, conditionally fitted hypotheses.

    Features have one row per observed image. Alternatives has shape
    (observations, compatible sources, residual coordinates). Clarifying which
    source is the original is not an input feature.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(alternatives, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 3 or len(x) != len(y) or not x.size or not y.size
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not 1 <= axis_count <= y.shape[-1] or rounds < 1
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Expected finite matching blur features and alternative coordinates")
    design = np.column_stack((np.ones(len(x)), x))
    design = np.repeat(design, y.shape[1], axis=0)
    target = y.reshape(len(design), -1)
    regularizer = penalty * np.eye(design.shape[1])
    regularizer[0, 0] *= 0.1
    shared = np.linalg.solve(design.T @ design + regularizer, design.T @ target)
    difference = target - design @ shared
    energy, axes = np.linalg.eigh(difference.T @ difference / len(difference))
    basis = axes[:, -axis_count:] * np.sqrt(np.maximum(0, energy[-axis_count:]))
    variants = np.zeros((2 * axis_count + 1, *shared.shape))
    for i, (axis, sign) in enumerate(product(basis.T[::-1], (1, -1)), 1):
        variants[i, 0] = sign * axis
    for _ in range(rounds):
        predicted = np.einsum("nf,kfd->nkd", design, variants)
        error = predicted - difference[:, None, :]
        assignments = np.einsum("nkd,nkd->nk", error, error).argmin(axis=1)
        for i in range(1, len(variants)):
            chosen = assignments == i
            matrices = design[chosen]
            values = difference[chosen]
            if len(matrices):
                variants[i] = np.linalg.solve(matrices.T @ matrices + regularizer, matrices.T @ values)
    return shared, variants


def residual_predictions(features, shared, variants, gain=1.0):
    """Predict all source coordinates from each observed feature vector."""
    design = np.column_stack((np.ones(len(features)), features))
    delta = np.einsum("nf,kfd->nkd", design, variants)
    return (design @ shared)[:, None, :] + gain * delta

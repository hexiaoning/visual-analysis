"""Summarize paired generator errors as a finite set of alternative styles."""

from numbers import Integral

import numpy as np


def residual_representatives(residuals, weights, budget, *, refinements=3):
    """Cover locally weighted residuals while reserving the unchanged prediction.

    Each row is a clear generator style minus its predicted style for a
    corresponding blurred capture. Weights describe relevance to the query.
    The result is a bank of style offsets. Its first row is always zero.
    """
    samples = np.asarray(residuals, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if (samples.ndim != 2 or not all(samples.shape) or not np.isfinite(samples).all()
            or mass.shape != (len(samples),) or not np.isfinite(mass).all()
            or np.any(mass < 0.) or not np.isfinite(mass.sum()) or mass.sum() <= 0.):
        raise ValueError("Expected a finite residual matrix and nonnegative weights with positive total")
    if (isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1
            or isinstance(refinements, bool) or not isinstance(refinements, Integral) or refinements < 0):
        raise ValueError("Expected a positive budget and a nonnegative refinement count")

    supported = mass > 0.
    samples, mass = samples[supported], mass[supported]
    mass /= mass.sum()
    # Merge duplicate offsets so they can contribute mass without using more slots.
    samples, inverse = np.unique(samples, axis=0, return_inverse=True)
    mass = np.bincount(inverse, weights=mass)
    squared_norm = np.einsum("ij,ij->i", samples, samples)
    span = np.maximum(squared_norm[:, None] + squared_norm[None, :] - 2. * samples @ samples.T, 0.)
    np.fill_diagonal(span, 0.)

    offsets = [np.zeros(samples.shape[1], dtype=np.float64)]
    nearest = squared_norm.copy()
    for _ in range(min(budget - 1, len(samples))):
        reductions = np.einsum("ij,j->i", np.maximum(nearest - span, 0.), mass)
        selected = int(np.argmax(reductions))
        if reductions[selected] <= np.finfo(np.float64).eps * squared_norm.max():
            break
        offsets.append(samples[selected])
        np.minimum(nearest, span[selected], out=nearest)

    centers = np.stack(offsets)
    for _ in range(refinements):
        delta = samples[:, None, :] - centers[None, :, :]
        assignment = np.argmin(np.einsum("ijk,ijk->ij", delta, delta), axis=1)
        for j in range(1, len(centers)):
            group = assignment == j
            if group.any():
                centers[j] = np.average(samples[group], weights=mass[group], axis=0)
    return centers

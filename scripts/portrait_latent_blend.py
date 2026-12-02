"""Fit small, convex combinations of generator styles to paired descriptor targets."""

from itertools import combinations

import numpy as np


def fit_latent_blend(descriptors, target, *, ridge=1.e-6):
    """Return the optimal nonnegative weights summing to one for up to eight styles."""
    basis = np.asarray(descriptors, dtype=np.float64)
    desired = np.asarray(target, dtype=np.float64)
    if (basis.ndim != 2 or not 1 <= len(basis) <= 8 or not basis.shape[1]
            or desired.shape != (basis.shape[1],) or not np.isfinite(basis).all()
            or not np.isfinite(desired).all() or not np.isfinite(ridge) or ridge <= 0.):
        raise ValueError("Expected up to eight finite descriptors, a matching target and positive ridge")

    errors = basis - desired
    gram = errors @ errors.T
    gram.flat[::len(gram) + 1] += ridge
    active = int(np.argmin(gram.diagonal()))
    weights = np.zeros(len(basis))
    weights[active] = 1.
    best = gram[active, active]
    for count in range(2, len(basis) + 1):
        for support in combinations(range(len(basis)), count):
            block = gram[np.ix_(support, support)]
            inverse = np.linalg.solve(block, np.ones(count))
            constrained = inverse / inverse.sum()
            if constrained.min() < -1.e-9:
                continue
            current = np.maximum(constrained, 0.)
            current /= current.sum()
            cost = float(current @ block @ current)
            if cost < best:
                weights.fill(0.)
                weights[list(support)] = current
                best = cost
    return weights

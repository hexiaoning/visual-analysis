"""Reference-only bounds on robust gradient matches in a candidate subspace."""
import numpy as np


def _grams(candidates, targets):
    # Use the cross products of the entire bank to avoid forming a large projector.
    products = candidates @ candidates.T
    values, directions = np.linalg.eigh(products)
    use = values > 1.e-12
    mapped = (targets @ candidates.T @ directions[:, use])/np.sqrt(values[use])
    return mapped @ mapped.T


def envelope(bank, offsets, *, iterations=48):
    """Relax each region to any unit vector in the candidate gradient span.

    For any simplex distribution over offsets, the minimum score cannot
    exceed the weighted average. Maximizing that average independently in
    each region gives a sum of projected norms. Every iterate bounds the
    worst-offset score, even when the minimum over distributions is inexact.
    The input lists contain unit vectors, before four-region averaging.
    """
    if (not bank or len(offsets) != len(bank) or type(iterations) is not int
            or iterations < 1):
        raise ValueError("Expected paired regions and at least one iteration")
    grams = []
    size = None
    for source, refs in zip(bank, offsets):
        x, y = np.asarray(source, float), np.asarray(refs, float)
        if (x.ndim != 2 or y.ndim != 2 or not len(x) or not len(y)
                or x.shape[1] != y.shape[1] or not x.shape[1]
                or (size is not None and len(y) != size)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Invalid feature matrices")
        size = len(y)
        grams.append(_grams(x, y))
    grams = np.stack(grams)
    weights = np.full(size, 1./size)
    best = np.inf
    for step in range(iterations):
        projected = grams @ weights
        norms = np.sqrt((projected @ weights).clip(min=0.))
        best = min(best, float(norms.mean()))
        gradient = (projected/np.maximum(norms[:, None], 1.e-10)).mean(0)
        rate = 2./(step+3)
        weights *= 1.-rate
        weights[gradient.argmin()] += rate
    return best

"""Score fixed, single-input candidate sets against all references, after generation."""
import numpy as np


def directed_coverage(distances, tolerances):
    """Find the least simultaneous error for every reference and the worst reference.

    Arrays have axes (reference, candidate, metric) and (reference, metric).
    A match requires one candidate to meet *every* tolerance on that reference.
    There is no requirement to match different references with different candidates.
    """
    costs = np.asarray(distances, dtype=np.float64)
    limits = np.asarray(tolerances, dtype=np.float64)
    if (costs.ndim != 3 or costs.shape[0] == 0 or costs.shape[2] == 0
            or limits.shape != (costs.shape[0], costs.shape[2])
            or not np.isfinite(costs).all() or not np.isfinite(limits).all()
            or (costs < 0).any() or (limits <= 0).any()):
        raise ValueError("Expected finite distances and strictly positive reference tolerances")
    if costs.shape[1] == 0:
        return dict(covered=False, hits=0, worst=None, choices=[None]*len(limits),
                    ratios=[None]*len(limits))
    errors = (costs/limits[:, None]).max(axis=2)
    choice = errors.argmin(axis=1)
    best = errors[np.arange(len(errors)), choice]
    return dict(covered=bool(np.all(best <= 1.)), hits=int(np.sum(best <= 1.)),
                worst=float(best.max()), choices=choice.tolist(), ratios=best.tolist())

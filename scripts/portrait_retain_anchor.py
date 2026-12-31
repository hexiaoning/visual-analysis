"""Keep a stable portrait proposal while looking for complementary details."""
from functools import lru_cache

import numpy as np


def retain(fit, stability, different, *, limit=2, threshold=.75):
    """Start with the most stable eligible entry. Ties preserve generator order.

    The difference predicate must be symmetric and reject changes of sharpness
    alone. The prefix is invariant to the requested output count.
    """
    f, q = np.asarray(fit, dtype=float), np.asarray(stability, dtype=float)
    if (f.ndim != 1 or f.shape != q.shape or not np.isfinite([f, q]).all()
            or (f < 0).any() or (f > 1).any() or (q < 0).any() or (q > 1).any()
            or type(limit) is not int or limit < 1 or not 0 <= threshold <= 1):
        raise ValueError("Expected aligned unit scores and positive integer capacity")
    indices = [i for i in range(len(f)) if f[i] >= threshold]
    kept = []
    for j in sorted(indices, key=lambda i: -q[i]):
        if all(different(i, j) for i in kept):
            kept.append(j)
            if len(kept) == limit:
                break
    return kept


def distinct_views(pictures, observation):
    """Compute scale residuals lazily and verify visible differences both ways."""
    from portrait_scale_residual import describe, distinct_detail
    from portrait_shutter_detail import different

    @lru_cache(None)
    def features(j):
        return describe(pictures[j], observation)

    def predicate(i, j):
        a, b = pictures[i], pictures[j]
        return bool(distinct_detail(features(i), features(j))
                    and different(a, b) and different(b, a))
    return predicate

def choose_group(groups, tolerance=.05):
    """Choose a complete, already deduplicated group without mixing scales.

    Group scores give the stability of each member. Prefer two alternatives
    only if both are close to the strongest available single hypothesis.
    """
    if not 0 <= tolerance <= 1:
        raise ValueError("Invalid stability tolerance")
    best = {}
    for name, scores in groups.items():
        if not 1 <= len(scores) <= 2 or not all(0 <= v <= 1 for v in scores):
            raise ValueError("Expected one or two normalized scores")
        size = len(scores)
        key = (min(scores), max(scores))
        if size not in best or key > best[size][0]:
            best[size] = key, name
    if not best:
        return None
    if 2 in best and (1 not in best or best[2][0][0]+tolerance >= best[1][0][0]):
        return best[2][1]
    return best[1][1]

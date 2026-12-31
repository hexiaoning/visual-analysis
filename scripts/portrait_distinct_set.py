"""Select mutually distinct proposals without a clear reference image."""
from itertools import combinations
from math import isfinite


def strongest_pair(agreement, distinct, *, minimum=.75):
    """Maximize the weaker fit, then the stronger fit, without forcing an anchor.

    The caller supplies a symmetric visual distinctness check. Check only pairs
    that could still win. Return a single best fit if all pairs are duplicates.
    """
    scores = tuple(agreement)
    if not all(isfinite(x) and 0 <= x <= 1 for x in (*scores, minimum)):
        raise ValueError("Expected finite agreements and minimum in [0, 1]")
    order = sorted((i for i, x in enumerate(scores) if x >= minimum),
                   key=lambda i: (-scores[i], i))
    # At equal weaker fit, compare stronger fits before breaking ties by index.
    for i, j in sorted(combinations(order, 2),
                       key=lambda p: (-scores[p[1]], -scores[p[0]], p)):
        if distinct(i, j):
            return i, j
    return tuple(order[:1])


def select(agreement, separation, *, anchor=None):
    """Exhaustive small-bank selector. Missing pair keys prohibit co-selection.

    When an anchor index is supplied, every eligible group must contain it.
    Maximize count, then total observed contour agreement, then separation.
    A complete tie falls back to the lowest indices. The caller must first
    remove invalid proposals and verify each allowed pair in both directions.
    """
    scores = tuple(agreement)
    n = len(scores)
    if not 1 <= n <= 16 or not all(isfinite(x) and 0 <= x <= 1 for x in scores):
        raise ValueError("Expected 1-16 finite contour agreements in [0, 1]")
    for (i, j), distance in separation.items():
        if (not isinstance(i, int) or not isinstance(j, int) or not 0 <= i < j < n
                or not isfinite(distance) or distance < 0):
            raise ValueError("Invalid distinct pair or separation")
    if anchor is not None and (type(anchor) is not int or not 0 <= anchor < n):
        raise ValueError("Invalid anchor index")
    for size in range(n, 0, -1):
        best = None
        for group in combinations(range(n), size):
            if anchor is not None and anchor not in group:
                continue
            pairs = tuple(combinations(group, 2))
            if not all(pair in separation for pair in pairs):
                continue
            key = (sum(scores[i] for i in group), sum(separation[p] for p in pairs))
            if best is None or key > best[0]:
                best = key, group
        if best is not None:
            return best[1]

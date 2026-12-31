"""Reference-only upper bounds for an aligned four-exposure development set."""
from itertools import combinations

import numpy as np


def consistent_coverage(gradient, appearance, distinct, *, slots=None):
    """Return the largest jointly explainable subset and individual ceilings.

    A candidate must pass both thresholds. For distinct references, each must
    prefer its own candidate by both metrics. Optional slot labels restrict a
    set to one rendering per original proposal. Similar references can share.
    No image-quality or visual duplicate gate is assumed here.
    """
    g, s = (np.asarray(matrix, dtype=float) for matrix in (gradient, appearance))
    if (g.ndim != 2 or s.shape != g.shape or not 1 <= g.shape[0] <= 4
            or not np.isfinite(g).all() or not np.isfinite(s).all()):
        raise ValueError("Expected finite, equally sized metric tables for 1-4 references")
    count, size = g.shape
    slots = list(range(size)) if slots is None else list(slots)
    if len(slots) != size:
        raise ValueError("Each candidate needs a slot")
    pairs = set()
    for i, j in distinct:
        if not all(isinstance(x, (int, np.integer)) and 0 <= x < count for x in (i, j)) or i == j:
            raise ValueError("Invalid distinct reference pair")
        pairs.add((min(i, j), max(i, j)))
    eligible = [np.flatnonzero(row).tolist() for row in (g >= .55) & (s >= .4)]
    valid = {}
    for i, j in combinations(range(count), 2):
        valid[i, j] = {
            (p, q) for p in eligible[i] for q in eligible[j]
            if (p == q or slots[p] != slots[q]) and
            ((i, j) not in pairs or
             (g[i, p] > g[i, q] and g[j, q] > g[j, p]
              and s[i, p] > s[i, q] and s[j, q] > s[j, p]))
        }

    best = {}

    def visit(i, assigned):
        nonlocal best
        if len(assigned) > len(best):
            best = assigned.copy()
        if len(assigned) + count - i <= len(best):
            return
        for p in eligible[i]:
            if all((q, p) in valid[j, i] for j, q in assigned.items()):
                assigned[i] = p
                visit(i + 1, assigned)
                del assigned[i]
                if len(best) == count:
                    return
        visit(i + 1, assigned)

    visit(0, {})
    return {
        "individual": sum(bool(row) for row in eligible),
        "pairs": [pair for pair in sorted(pairs) if valid[pair]],
        "assignment": best,
    }

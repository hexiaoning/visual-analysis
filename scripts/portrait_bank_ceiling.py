"""Reference-only upper bounds for an aligned four-exposure development set."""
from itertools import combinations

import numpy as np


def consistent_coverage(gradient, appearance, distinct, *, slots=None, margin=0.):
    """Return the largest jointly explainable subset and individual ceilings.

    A candidate must pass both thresholds. For distinct references, each must
    prefer its own candidate by both metrics. Optional slot labels restrict a
    set to one rendering per original proposal. Similar references can share.
    A leading view axis requires the *same* assignment and strict preference
    beyond margin in every view. No visual duplicate gate is assumed here.
    """
    g, s = (np.asarray(matrix, dtype=float) for matrix in (gradient, appearance))
    if (g.ndim not in (2, 3) or s.shape != g.shape or not 1 <= g.shape[-2] <= 4
            or not g.shape[0] or not np.isfinite(margin) or margin < 0
            or not np.isfinite(g).all() or not np.isfinite(s).all()):
        raise ValueError("Expected finite, equally sized metric tables for 1-4 references")
    if g.ndim == 2:
        g, s = g[None], s[None]
    count, size = g.shape[1:]
    slots = list(range(size)) if slots is None else list(slots)
    if len(slots) != size:
        raise ValueError("Each candidate needs a slot")
    pairs = set()
    for i, j in distinct:
        if not all(isinstance(x, (int, np.integer)) and 0 <= x < count for x in (i, j)) or i == j:
            raise ValueError("Invalid distinct reference pair")
        pairs.add((min(i, j), max(i, j)))
    eligible = [np.flatnonzero(row).tolist()
                for row in np.all((g >= .55) & (s >= .4), axis=0)]
    metrics = np.concatenate((g, s))
    valid = {}
    for i, j in combinations(range(count), 2):
        if (i, j) in pairs:
            def prefers(k):
                values = metrics[:, k]
                return np.all(values[:, :, None] - values[:, None, :] > margin, axis=0)
            compatible = prefers(i) & prefers(j).T
        valid[i, j] = {
            (p, q) for p in eligible[i] for q in eligible[j]
            if (p == q or slots[p] != slots[q]) and
            ((i, j) not in pairs or compatible[p, q])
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

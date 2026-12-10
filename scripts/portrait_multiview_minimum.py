"""Find the exact smallest worst-view score with safe partial-score pruning."""

from itertools import chain
from math import floor, isfinite
from numbers import Integral

import numpy as np


def quantile_at_least(parts, size, level, cutoff):
    """Prove a linear quantile is at least the cutoff using disjoint samples.

    The parts must contain exact values from distinct entries of the complete
    array. There is no requirement to evaluate its remaining entries.
    """
    if (isinstance(size, bool) or not isinstance(size, Integral) or size < 1
            or not 0 <= level <= 1 or not isfinite(cutoff)):
        raise ValueError("Expected a positive array size, quantile, and finite cutoff")
    required = size - floor((size - 1) * level)
    above = 0
    for part in parts:
        above += int(np.count_nonzero(np.asarray(part, dtype=np.float64) >= cutoff))
        if above >= required:
            return True
    return False


def minimum_worst_view(count, views, evaluate, seed_indices=(), *, can_reject=None):
    """Minimize max(view scores), returning a fully evaluated minimizing row.

    Each view is a lower bound on the maximum. An incomplete row can be
    discarded once any of its scores equals or exceeds a known complete score.
    Views that were limiting on the current best row are tried first. A
    supplied predicate may reject a row when it proves that its score for
    that view reaches the incumbent; surviving rows use the exact evaluator.
    """
    labels = tuple(views)
    seeds = tuple(dict.fromkeys(seed_indices))
    if (count < 1 or not labels or len(set(labels)) != len(labels)
            or any(i < 0 or i >= count for i in seeds)):
        raise ValueError("Expected a nonempty candidate and view collection")

    order = labels
    seed_set = set(seeds)
    candidates = chain(seeds, (i for i in range(count) if i not in seed_set))
    counts = dict.fromkeys(labels, 0)
    best = None
    cap = float("inf")
    completed = 0
    pruned = 0
    early = 0
    for index in candidates:
        scores = {}
        for view in order:
            if can_reject is not None and best is not None and can_reject(index, view, cap):
                early += 1
                pruned += 1
                break
            value = float(evaluate(index, view))
            if not isfinite(value):
                raise ArithmeticError("A candidate view returned a nonfinite score")
            counts[view] += 1
            scores[view] = value
            if value >= cap:
                pruned += 1
                break
        else:
            completed += 1
            cap = max(scores.values())
            best = dict(index=index, score=cap, views=scores)
            order = tuple(sorted(labels, key=scores.__getitem__, reverse=True))
    result = dict(best=best, candidate_count=count, fully_scored=completed,
                  rejected_by_partial_score=pruned, view_evaluations=counts)
    if can_reject is not None:
        result["rejected_without_full_view"] = early
    return result

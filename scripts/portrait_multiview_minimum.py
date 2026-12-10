"""Find the exact smallest worst-view score with safe partial-score pruning."""

from itertools import chain
from math import isfinite


def minimum_worst_view(count, views, evaluate, seed_indices=()):
    """Minimize max(view scores), returning a fully evaluated minimizing row.

    Each view is a lower bound on the maximum. An incomplete row can be
    discarded once any of its scores equals or exceeds a known complete score.
    Views that were limiting on the current best row are tried first.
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
    for index in candidates:
        scores = {}
        for view in order:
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
    return dict(best=best, candidate_count=count, fully_scored=completed,
                rejected_by_partial_score=pruned, view_evaluations=counts)

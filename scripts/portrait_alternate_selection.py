"""Constrained selection among alternate renders of each existing portrait."""
from itertools import combinations, product

import numpy as np


def select_alternates(groups, scores, similarities, different):
    """Return one index per group with every selected pair visually distinct.

    Indices refer to the same image bank for both score vectors and different.
    The caller supplies a symmetric difference test, including registration.
    Group order breaks ties. Intended for small research banks.
    """
    groups = tuple(tuple(group) for group in groups)
    scores = np.asarray(scores, dtype=np.float32)
    similarities = np.asarray(similarities, dtype=np.float32)
    if (not groups or any(not group for group in groups)
            or scores.ndim != 1 or scores.shape != similarities.shape
            or not np.isfinite(scores).all() or not np.isfinite(similarities).all()):
        raise ValueError("Expected nonempty groups and finite paired scores")
    for group in groups:
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(scores)
               for i in group):
            raise ValueError("Candidate index outside the image bank")

    def utility(ids):
        indices = list(ids)
        return float(scores[indices].mean()-.32*np.ptp(similarities[indices]))

    cache = {}
    for ids in sorted(product(*groups), key=utility, reverse=True):
        for a, b in combinations(ids, 2):
            pair = (min(a, b), max(a, b))
            if pair not in cache:
                cache[pair] = a != b and different(a, b)
            if not cache[pair]:
                break
        else:
            return ids
    return None

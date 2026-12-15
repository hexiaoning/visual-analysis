"""Select representatives of an already replay-checked, aligned face pool.

This is coverage of the generated proposals only. Neither the matching cost
nor its improvement is an estimate of the probability of the real face.
"""
from itertools import combinations

import numpy as np

import portrait_feature_patterns as patterns


def representatives(distances, conflicts, penalty, budget):
    """Enumerate distinct covers of a small pool, protecting the worst match."""
    costs = np.asarray(penalty, dtype=float)
    n = costs.size
    if costs.shape != (n,) or not 1 <= n <= 12:
        raise ValueError("expected 1 to 12 candidate penalties")
    if not isinstance(budget, int) or not 1 <= budget <= n:
        raise ValueError("invalid budget")
    gaps = np.asarray(distances, dtype=float)
    blocked = np.asarray(conflicts, dtype=bool)
    for matrix in (gaps, blocked):
        if matrix.shape != (n, n) or not np.array_equal(matrix, matrix.T) or matrix.diagonal().any():
            raise ValueError("expected symmetric pair data with zero diagonal")
    if any(not np.isfinite(x).all() or x.min() < 0 for x in (costs, gaps)):
        raise ValueError("invalid loss")
    loss = gaps + costs[None, :]

    def feasible():
        for group in combinations(range(n), budget):
            if any(blocked[i, j] for i, j in combinations(group, 2)):
                continue
            nearest = loss[:, group].min(axis=1)
            yield (float(nearest.max() + nearest.mean()), group)

    try:
        return min(feasible())[1]
    except ValueError as exc:
        raise ValueError("no distinct set fits this budget") from exc


def select(pictures, errors, different, budget):
    """Keep the previous replay gate, without requiring the first portrait."""
    n = len(pictures)
    cost = np.asarray(errors, dtype=float)
    if not 1 <= n <= 12 or cost.shape != (n,) or not np.isfinite(cost).all() or cost.min() < 0:
        raise ValueError("invalid candidate pool")
    if any(img.shape != (512, 512, 3) or img.dtype != np.uint8 for img in pictures):
        raise ValueError("expected aligned BGR images")
    ids = [i for i in range(n) if cost[i] <= np.sqrt(2.) * cost[0]]
    patches = [patterns.patches(pictures[i]) for i in ids]
    gaps = np.zeros((len(ids), len(ids)))
    blocked = np.zeros_like(gaps, dtype=bool)
    for i, j in combinations(range(len(ids)), 2):
        scores = patterns.gaps(patches[i], patches[j])
        # One unit corresponds to the contour thresholds on both scales.
        local = np.maximum(scores, 0.) / np.array([[.22], [.065]])
        gaps[i, j] = gaps[j, i] = local.mean()
        blocked[i, j] = blocked[j, i] = not different(ids[i], ids[j])

    # Penalize high projection corrections and weak eye/mouth texture.
    # Cap both terms so a unique appearance outweighs a sharper duplicate.
    energy = np.array([np.median([area.std() for area in fine]) for fine, _ in patches])
    strength = np.minimum(1., energy / max(1., np.median(energy)))
    penalty = .5 * cost[ids] / max(1., cost[0]) + .25 * (1. - strength)
    selected = representatives(gaps, blocked, penalty, budget)
    return [ids[i] for i in selected]

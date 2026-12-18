"""Offer additional complete portraits only when every retained pair passes visibility."""
from itertools import combinations

import numpy as np

import portrait_brow_eye_budget as budget


def expand(record):
    """Retain the shortlist. Exhaustively test compatible extensions in the 13-image pool."""
    ids = list(record['ids'])
    edges = np.asarray(record['edges'])
    eligible = np.asarray([r['eligible'] for r in record['diagnostics']])
    distances = np.asarray(record['distances'], float)
    n = len(budget.LABELS)
    if (not ids or any(type(j) is not int or not 0 <= j < n for j in ids)
            or len(set(ids)) != len(ids) or edges.shape != (n, n) or edges.dtype != bool
            or not np.array_equal(edges.T, edges) or edges.diagonal().any()
            or eligible.shape != (n,) or eligible.dtype != bool or not eligible[ids].all()
            or distances.shape != (n, n) or not np.isfinite(distances).all()
            or not np.allclose(distances.T, distances) or np.any(distances < 0.)
            or any(not edges[i, j] for i, j in combinations(ids, 2))):
        raise ValueError('Inconsistent portrait shortlist or visibility graph')
    remaining = [j for j in range(n) if eligible[j] and edges[ids, j].all()]

    def rank(additions):
        d = distances[eligible][:, ids+list(additions)].min(1)
        return float(d.max()), float(d.mean()), additions

    for size in range(len(remaining), 0, -1):
        sets = (group for group in combinations(remaining, size)
                if all(edges[i, j] for i, j in combinations(group, 2)))
        best = min(sets, key=rank, default=None)
        if best is not None:
            return ids+list(best)
    return ids


def predict(raw, bank, upsample, decode, model, infer, *, high_recall=False):
    """Select from one observation, with no new decodes for the expanded shortlist."""
    parents = list(budget.joint.aperture.predict(raw, bank, upsample, decode))
    pics = parents+[q for q, _ in budget.variants(raw, parents, model, infer)]
    graph = budget.joint.select(raw, pics, model, infer)
    ids = expand(graph) if high_recall else graph['ids']
    return [(budget.LABELS[i], pics[i]) for i in ids]

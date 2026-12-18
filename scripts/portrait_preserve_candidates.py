"""Conservative expansion of a shortlist under fixed per-pair visibility gates."""
from itertools import combinations
import numpy as np


def expand(record, *, original_count=9):
    """Return all previous choices unchanged, followed by at most 5 - n additions."""
    old = record['old']
    good = np.asarray([item['eligible'] for item in record['diagnostics']])
    edges = np.asarray(record['edges'])
    distance = np.asarray(record['distances'], float)
    size = good.size
    if (type(original_count) is not int or not 1 <= original_count < size <= 13
            or not 1 <= len(old) <= 5 or len(set(old)) != len(old)
            or any(type(i) is not int or not 0 <= i < original_count for i in old)
            or good.shape != (size,) or good.dtype != bool or not good[old].all()
            or edges.shape != (size, size) or edges.dtype != bool
            or edges.diagonal().any() or not np.array_equal(edges, edges.T)
            or distance.shape != edges.shape or not np.isfinite(distance).all()
            or np.any(distance < 0.) or not np.allclose(distance, distance.T)
            or not all(edges[i, j] for i, j in combinations(old, 2))):
        raise ValueError('Invalid previous shortlist or appearance graph')
    pool = [i for i in range(original_count, size) if good[i] and all(edges[i, j] for j in old)]

    def key(add):
        ids = list(old)+list(add)
        residual = distance[good][:, ids].min(1)
        return (-len(add), residual.max(), residual.mean(), add)

    variants = (p for n in range(min(len(pool), 5-len(old))+1)
                for p in combinations(pool, n) if all(edges[i, j] for i, j in combinations(p, 2)))
    return list(old)+list(min(variants, key=key))

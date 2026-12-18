"""Exact worst-case selection with an explicit pairwise visibility constraint."""
from functools import lru_cache
import numpy as np

import portrait_balanced_frontier as previous
from portrait_appearance_radius import pairwise
from portrait_phase_registration import variants
from portrait_texture_alignment import descriptors


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def _mask(values):
    return sum(1 << int(i) for i in np.flatnonzero(values))


def _feasible(dist, compatible, eligible, radius):
    """Cover every column while selecting mutually compatible rows only."""
    hits = [_mask(row) for row in dist <= radius]
    rows = [_mask(col) for col in dist.T <= radius]

    @lru_cache(maxsize=4096)
    def search(remaining, pool):
        if not remaining:
            return ()
        # A witness must be covered by one of its remaining rows. Test only
        # the first such row in each branch to avoid counting permutations.
        choices = min((rows[j] & pool for j in _bits(remaining)), key=int.bit_count)
        for i in sorted(_bits(choices), key=lambda v: -(hits[v] & remaining).bit_count()):
            pool &= ~(1 << i)
            tail = search(remaining & ~hits[i], pool & compatible[i])
            if tail is not None:
                return (i,)+tail
        return None

    answer = search((1 << len(rows))-1, eligible)
    search.cache_clear()
    return answer


def solve(distances, graph):
    """Find the exact smallest possible maximum distance, then fill visible gaps."""
    d = np.asarray(distances, float)
    edges = np.asarray(graph['edges'])
    good = np.array([r['eligible'] for r in graph['diagnostics']])
    n = len(good)
    if (not 1 <= n <= 64 or good.shape != (n,) or good.dtype != bool or not good.any()
            or edges.shape != (n, n) or edges.dtype != bool or not np.array_equal(edges, edges.T)
            or edges.diagonal().any() or d.ndim != 2 or len(d) != n or not d.shape[1]
            or not np.isfinite(d).all() or (d < 0.).any()):
        raise ValueError('Invalid distance matrix, admissibility or visibility')
    eligible = _mask(good)
    compatible = [_mask(row) for row in edges]
    limits = np.unique(d[good])
    lo = limits.searchsorted(d[good].min(0).max())
    hi = limits.searchsorted(d[good].max(1).min())
    while lo < hi:
        mid = (lo+hi)//2
        if _feasible(d, compatible, eligible, limits[mid]) is None:
            lo = mid+1
        else:
            hi = mid
    ids = list(_feasible(d, compatible, eligible, limits[lo]))
    pool = eligible
    for i in ids:
        pool &= compatible[i]

    def key(j, chosen):
        margin = d[chosen+[j]].min(0)
        return float(margin.max()), float(margin.mean()), j

    while pool:
        j = min(_bits(pool), key=lambda i: key(i, ids))
        ids.append(j)
        pool &= compatible[j]

    ordered = []
    while ids:
        j = min(ids, key=lambda i: key(i, ordered))
        ordered.append(j)
        ids.remove(j)
    margin = d[ordered].min(0)
    return dict(ids=ordered, radius=float(margin.max()), witness=int(margin.argmax()),
                average=float(margin.mean()))


def choose(images, states, graph, *, mode='appearance'):
    x = np.asarray(states, float)
    if len(images) != len(x):
        raise ValueError('Missing candidates')
    if mode == 'appearance':
        cost = pairwise(x, [descriptors(p) for p in images])
    elif mode == 'minimax':
        x = previous.cover.states9(x)
        delta = (x[:, None]-x)*previous.WEIGHT
        cost = np.sqrt(np.mean(delta**2, axis=2)*1.5)
        cost = cost[:, [q['eligible'] for q in graph['diagnostics']]]
    else:
        raise ValueError('Unknown selection policy')
    return solve(cost, graph)


def extend(raw, images, record, prior, infer):
    if len(images) < 5 or len(images) > 37 or np.shape(record['points']) != (len(images), 98, 2):
        raise ValueError('Missing parents or measurements')
    proposals = list(variants(raw, images, record, prior))
    extra = [p for p, _ in proposals]
    pts = list(np.float32(record['points']))
    pts += [previous.cover.pose.stats.locate(p, infer) for p in extra]
    pics = list(images)+extra
    states, graph = previous.sampler.graph(pics, pts)
    return pics, dict(**graph, states=states.tolist(), points=np.array(pts).tolist(),
                      recipes=[q for _, q in proposals])


def predict(raw, guides, upsample, decode, bank, response, model, residual, infer, prior, *,
            mode='appearance'):
    images, record, labels = previous.generate(raw, guides, upsample, decode, bank, response,
                                              model, residual, infer)
    pool, report = extend(raw, images, record, prior, infer)
    selected = choose(pool, report['states'], report, mode=mode)
    labels += [f'phase-{i+1}' for i in range(len(pool)-len(images))]
    return [(labels[j], pool[j]) for j in selected['ids']]

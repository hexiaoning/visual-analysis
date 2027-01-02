"""Cross-family single-exposure screening and separate paired reference diagnostics."""
from itertools import combinations
import numpy as np


def assemble(base, motion, detail):
    """Keep exactly one copy of the common center, then eight variants per model."""
    for group in (base, motion, detail):
        if group.shape != (9, 512, 512, 3) or group.dtype != np.uint8:
            raise ValueError("expected three banks of nine aligned BGR8 portraits")
        if not np.array_equal(group[0], base[0]):
            raise ValueError("inconsistent center")
    return np.concatenate((base, motion[1:], detail[1:]))


def best_set(values, edges):
    """Find a maximum clique. Tie-break by aggregate evidence, then input order."""
    if not 1 <= len(values) <= 25 or any(x is not None and not np.isfinite(x) for x in values):
        raise ValueError("invalid evidence")
    neighbors = [0]*len(values)
    for i, j in edges:
        if not 0 <= i < j < len(values):
            raise ValueError("bad edge")
        neighbors[i] |= 1 << j
    best, score = (), 0.

    def visit(ids, total, remaining):
        nonlocal best, score
        if (len(ids), total) > (len(best), score):
            best, score = ids, total
        while remaining and len(ids)+remaining.bit_count() >= len(best):
            bit = remaining & -remaining
            j = bit.bit_length()-1
            remaining ^= bit
            visit(ids+(j,), total+values[j], remaining & neighbors[j])

    visit((), 0., sum(1 << i for i, v in enumerate(values) if v is not None))
    return list(best)


def screen_pool(raw, frames, calibration, detect, similarity):
    from portrait_exposure_replay_1038 import screen
    from portrait_shape_veto_1043 import layout, distance
    from portrait_retain_anchor import distinct_views
    from portrait_aligned_novelty_1020 import distinct
    x = np.asarray(similarity, float)
    if len(frames) != 25 or x.shape != (25,) or not np.isfinite(x).all():
        raise ValueError("one score per bank entry required")
    rows = [screen(raw, [q], calibration, detect)['rows'][0] for q in frames]
    ok = [i for i, r in enumerate(rows) if r['clear'] and r['detector'] >= .32
          and min(r['eye'], r['train']) >= .55]
    scores = [None]*len(rows)
    shapes = {}
    median = np.median(x[ok]) if ok else 0.
    for j in ok:
        r = rows[j]
        scores[j] = float(r['eye']+r['train']+np.clip(x[j]-median, -.02, .02))
        shapes[j] = layout(frames[j])
    different = distinct_views(frames, raw)
    links = [(i, j) for i, j in combinations(ok, 2)
             if distance(shapes[i], shapes[j]) > .16 and different(i, j)
             and distinct(frames[i], frames[j])]
    return dict(rows=rows, eligible=ok, links=links, ids=best_set(scores, links))


def pair_audit(rows, pairs, ids, edges):
    """Measure overlap and one-to-one coverage without feeding answers to selection."""
    hit = np.asarray(rows)
    if hit.dtype != bool or hit.ndim != 2 or not set(ids) <= set(range(hit.shape[1])):
        raise ValueError("invalid reference match matrix")
    allowed = set(ids)
    links = {tuple(sorted(link)) for link in edges}
    results = []
    for a, b in pairs:
        if not 0 <= a < b < len(hit):
            raise ValueError("invalid reference pair")
        left = sorted(allowed.intersection(np.flatnonzero(hit[a]).tolist()))
        right = sorted(allowed.intersection(np.flatnonzero(hit[b]).tolist()))
        shared = sorted(set(left).intersection(right))
        matches = [(i, j) for i in left for j in right
                   if i != j and tuple(sorted((i, j))) in links]
        exclusive = [(i, j) for i, j in matches if i not in shared and j not in shared]
        results.append(dict(pair=[a, b], shared=shared, matches=matches, exclusive=exclusive))
    return results


def compact(frames, eligible, values, limit=9):
    """Reference-free internal shortlist by farthest-first facial layout."""
    from portrait_shape_veto_1043 import layout
    if (type(limit) is not int or limit < 1 or len(frames) != len(values)
            or not np.isfinite(values).all() or not set(eligible) <= set(range(len(frames)))):
        raise ValueError("invalid shortlist")
    remaining = sorted(set(eligible))
    if not remaining:
        return []
    v = np.stack([layout(frames[j]) for j in remaining])
    v = v/np.sqrt((v*v).sum((2, 3, 4), keepdims=True)+4.)
    coords = dict(zip(remaining, v.reshape(len(v), -1)))
    distances = {j: np.inf for j in remaining}
    selected = []
    while remaining and len(selected) < limit:
        j = max(remaining, key=lambda k: (distances[k], values[k]))
        selected.append(j)
        remaining.remove(j)
        for k in remaining:
            distances[k] = min(distances[k], float(np.linalg.norm(coords[k]-coords[j])))
    return selected
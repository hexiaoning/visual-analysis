"""Screen original proposals before pruning alternatives on rendered appearance."""
from itertools import combinations
import numpy as np

import portrait_opening as opening
import portrait_screen_rolloff as rolloff
from portrait_screen_alternatives import band, distance
from portrait_shutter_detail import different


def largest(count, relation):
    """Favor cardinality, then replay rank, over one render per source."""
    if type(count) is not int or not 0 <= count <= 160:
        raise ValueError('Invalid candidate count')
    best = ()
    valid = {}
    for i in range(count):
        for j in range(i+1, count):
            valid[i, j] = relation(i, j)
    for size in (3, 2, 1):
        for ids in combinations(range(count), size):
            if all(valid[p] for p in combinations(ids, 2)):
                return ids
    return best


def choose(observed, anchor, proposals, graph, infer, minimum, *, shadow=False):
    """Observed and anchor are two representations of the same screen capture."""
    n = len(proposals)
    e = np.asarray(graph['edges'])
    eligible = np.asarray([r['eligible'] for r in graph['diagnostics']])
    if (not 1 <= n <= 160 or e.shape != (n, n) or e.dtype != bool
            or e.diagonal().any() or not np.array_equal(e, e.T)
            or eligible.shape != (n,) or eligible.dtype != bool or not np.isfinite(minimum)):
        raise ValueError('Invalid display constraints')
    options = dict(shadow=True) if shadow else {}
    candidates, report = [], []
    for j, q in enumerate(proposals):
        if not eligible[j]:
            continue
        best = None
        for mode, image, replay, score, strength, ok, _ in rolloff.screen(observed, anchor, q, **options):
            rank = score['mean']*score['correlation']
            passed = bool(ok and score['mean'] >= minimum and np.isfinite(rank))
            report.append(dict(source=j, mode=mode, score=score, strength=strength, passed=passed))
            if passed and (best is None or rank > best[0]):
                best = (rank, j, image, replay, len(report)-1)
        if best is not None:
            candidates.append(best)
    candidates.sort(key=lambda row: -row[0])
    bands = [band(t[2], (.8, 4.)) for t in candidates]
    measurements = [opening.measure(t[2], infer) for t in candidates]
    passed_pairs = []

    def compatible(i, j):
        a, b = candidates[i], candidates[j]
        if not e[a[1], b[1]]:
            return False
        first, second = measurements[i], measurements[j]
        region = opening.change(first, second, distance(bands[i], bands[j]))
        if not region or opening.change(second, first, distance(bands[j], bands[i])) != region:
            return False
        if different(a[2], b[2]) and different(b[2], a[2]):
            passed_pairs.append([a[1], b[1], region])
            return True
        return False

    chosen = largest(len(candidates), compatible)
    return [(candidates[i][2], candidates[i][3], report[candidates[i][4]]) for i in chosen], dict(
        rows=report, pairs=passed_pairs, ranked=[c[1] for c in candidates],
        openings=[m.tolist() if m is not None else None for m in measurements])

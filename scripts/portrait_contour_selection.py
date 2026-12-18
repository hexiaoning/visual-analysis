"""Select a set of complete, visibly distinct faces against plausible contours."""
from itertools import combinations

import numpy as np

import portrait_contour_evidence as evidence


def choose(states, graph, targets, count=None):
    """Exact search among the 13 inputs. Do not fill slots with lookalikes."""
    states, targets = np.asarray(states, float), np.asarray(targets, float)
    edges = np.asarray(graph['edges'])
    keep = np.asarray([v['eligible'] for v in graph['diagnostics']])
    if (states.shape != (13, 6) or targets.ndim != 2 or targets.shape[1] != 6
            or not len(targets) or not np.isfinite(states).all()
            or not np.isfinite(targets).all() or edges.shape != (13, 13)
            or edges.dtype != bool or not np.array_equal(edges, edges.T)
            or edges.diagonal().any() or keep.shape != (13,) or keep.dtype != bool
            or not keep.any() or (count is not None and
                                  (type(count) is not int or not 1 <= count <= 13))):
        raise ValueError('Invalid facial evidence or quality graph')
    distances = evidence.pose._distance(states, targets)
    eligible = np.flatnonzero(keep).tolist()
    size = count or 1
    limit = count or len(eligible)
    # Every scenario is covered by one complete photograph. Do not mix
    # independent best eyes, nose or mouth from different candidates.
    def rank(ids):
        closest = distances[list(ids)].min(0)
        return (.55*closest.mean()+.30*np.mean(closest**4)**.25+.15*closest.max(),
                len(ids), ids)

    pool = (ids for n in range(size, limit+1) for ids in combinations(eligible, n)
            if all(edges[i, j] for i, j in combinations(ids, 2)))
    best = min(pool, key=rank, default=None)
    if best is None:
        raise ValueError('No mutually distinct set of this size')
    result = []
    while len(result) < len(best):
        result.append(min((i for i in best if i not in result),
                          key=lambda i: rank(tuple(result+[i]))))
    return result


def shortlist(raw, pics, bank, infer, *, high_recall=False):
    graph = evidence.select(pics, infer)
    if not evidence.CAMERA.contains(raw, pics[0]):
        raise ValueError('Mismatched input')
    states = np.stack([evidence.pose.stats.measurements(
        evidence.pose.stats.locate(p, infer)) for p in pics])/evidence.S
    mean = evidence.center(raw, states[:5], bank)
    targets = evidence.support(mean, bank['residual'])
    return choose(states, graph, targets, None if high_recall else len(graph['ids']))


def predict(raw, guides, upsample, decode, bank, response, infer, *, high_recall=False):
    parents = list(evidence.pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[q for q, _ in evidence.variants(raw, parents, bank, response, infer)]
    indices = shortlist(raw, pics, bank, infer, high_recall=high_recall)
    return [(evidence.LABELS[i], pics[i]) for i in indices]

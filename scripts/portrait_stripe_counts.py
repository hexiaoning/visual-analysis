"""Exact tail-count search for a chain of neighboring portrait regions."""

from numbers import Integral

import numpy as np


def dependency_bands(spans, size):
    """Partition the display into bands that each depend on two neighbors.

    The supplied half-open intervals must bound every affected output pixel,
    including interpolation and any later perceptual filters.
    """
    spans = tuple(tuple(row) for row in spans)
    if (not isinstance(size, Integral) or size < 1 or len(spans) < 2 or
            any(len(s) != 2 or not all(isinstance(v, Integral) for v in s)
                or not 0 <= s[0] < s[1] <= size for s in spans)):
        raise ValueError("Expected at least two valid display intervals")
    if any(a[0] > b[0] or a[1] > b[1] for a, b in zip(spans, spans[1:])):
        raise ValueError("Intervals must follow the stripe order")
    cuts = [0]
    for earlier, later in zip(spans, spans[2:]):
        if earlier[1] > later[0]:
            raise ValueError("Nonadjacent stripes can affect the same output pixel")
        cuts.append((earlier[1] + later[0]) // 2)
    cuts.append(size)
    return tuple(zip(cuts, cuts[1:]))


def minimum_chain_counts(costs):
    """Minimize integer counts over the complete product of stripe options.

    Each edge array has dimensions (thresholds, left choices, right choices).
    Each threshold is optimized independently. A minimizing path for one
    threshold need not minimize the counts at other thresholds.
    """
    edges = tuple(np.asarray(edge) for edge in costs)
    if not edges or any(a.ndim != 3 or min(a.shape) == 0 or a.dtype.kind not in 'iu'
                        or a.min() < 0 for a in edges):
        raise ValueError("Expected nonempty arrays of nonnegative integer costs")
    if any(a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]
           for a, b in zip(edges, edges[1:])):
        raise ValueError("Adjacent choice counts and all threshold counts must agree")
    if sum(int(a.max()) for a in edges) > np.iinfo(np.int64).max:
        raise OverflowError("Path count can overflow int64")
    count, width, _ = edges[0].shape
    best = np.zeros((count, width), np.int64)
    links = []
    for edge in edges:
        options = best[:, :, None] + edge.astype(np.int64, copy=False)
        links.append(np.argmin(options, axis=1))
        best = np.min(options, axis=1)
    paths = np.empty((count, len(edges) + 1), np.intp)
    paths[:, -1] = best.argmin(axis=1)
    rows = np.arange(count)
    for index in reversed(range(len(edges))):
        paths[:, index] = links[index][rows, paths[:, index + 1]]
    return best[rows, paths[:, -1]], paths


def independent_tail_histogram(changes):
    """Count all independent addresses by edit count and change in tail size.

    Each row lists signed count differences versus the unchanged option at
    index zero. The caller must ensure that the affected output supports
    are disjoint. Repeated costs still represent separate addresses.
    """
    rows = tuple(np.asarray(row) for row in changes)
    if not rows or any(row.ndim != 1 or not row.size or row.dtype.kind not in 'iu'
                       or row[0] != 0 for row in rows):
        raise ValueError("Each independent region needs an unchanged first option")
    counts = [{0: 1}]
    for row in rows:
        options = {}
        for value in row[1:]:
            key = int(value)
            options[key] = options.get(key, 0) + 1
        counts.append({})
        for edited in range(len(counts) - 1, 0, -1):
            dest = counts[edited]
            for before, frequency in counts[edited - 1].items():
                for change, repeats in options.items():
                    after = before + change
                    dest[after] = dest.get(after, 0) + repeats * frequency
    return counts

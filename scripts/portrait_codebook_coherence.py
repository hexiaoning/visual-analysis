"""Join whole-portrait code fields using a spatially coherent binary cut."""

from collections import deque
from numbers import Integral

import numpy as np


def integer_min_cut(unary, edges):
    """Return source-side sites of an integer-capacity minimum cut."""
    count = len(unary)
    source, sink = count, count + 1
    residual = [{} for _ in range(count + 2)]

    def connect(a, b, forward, reverse=0):
        residual[a][b] = int(forward)
        residual[b][a] = int(reverse)

    for i, value in enumerate(unary):
        if value > 0:
            connect(source, i, value)
        elif value < 0:
            connect(i, sink, -value)
    for a, b, cost in edges:
        connect(a, b, cost, cost)

    while True:
        parents = {source: source}
        queue = deque([source])
        while queue and sink not in parents:
            a = queue.popleft()
            for b, capacity in residual[a].items():
                if capacity > 0 and b not in parents:
                    parents[b] = a
                    queue.append(b)
        if sink not in parents:
            return np.fromiter((i in parents for i in range(count)), dtype=bool, count=count)

        path = []
        b = sink
        while b != source:
            a = parents[b]
            path.append((a, b))
            b = a
        amount = min(residual[a][b] for a, b in path)
        for a, b in path:
            residual[a][b] -= amount
            residual[b][a] += amount


def coherent_codebook_labels(benefit, allowed, horizontal, vertical, target):
    """Choose a cut near the requested donor count and an equal-count unary control.

    Benefit rewards choosing the donor at each site. Horizontal and vertical
    weights penalize a switch of source across adjacent allowed sites. A single
    bias varies the cut's count, which can move in jumps. The target therefore
    guides the bias search, and the control matches the actual selected count.
    """
    benefit = np.asarray(benefit, dtype=np.float64)
    allowed = np.asarray(allowed)
    horizontal = np.asarray(horizontal, dtype=np.float64)
    vertical = np.asarray(vertical, dtype=np.float64)
    if (benefit.ndim != 2 or not all(benefit.shape) or allowed.dtype != np.bool_
            or allowed.shape != benefit.shape):
        raise ValueError("Expected a finite benefit matrix and boolean support of the same shape")
    height, width = benefit.shape
    if (horizontal.shape != (height, width - 1) or vertical.shape != (height - 1, width)
            or not all(np.isfinite(x).all() for x in (benefit, horizontal, vertical))
            or np.any(horizontal < 0.) or np.any(vertical < 0.)):
        raise ValueError("Expected finite site rewards and nonnegative four-neighbor costs")
    if (isinstance(target, bool) or not isinstance(target, Integral)
            or not 0 <= target <= int(allowed.sum())):
        raise ValueError("Expected a target within the number of allowed sites")

    ids = np.arange(benefit.size).reshape(benefit.shape)
    scale = 65536 / max(np.abs(benefit).max(), horizontal.max(initial=0.), vertical.max(initial=0.), 1.)
    edges = []
    for a, b, weights in ((ids[:, :-1], ids[:, 1:], horizontal), (ids[:-1], ids[1:], vertical)):
        costs = np.rint(weights * scale).astype(np.int64)
        keep = (costs > 0) & allowed.flat[a] & allowed.flat[b]
        edges.extend(zip(a[keep].tolist(), b[keep].tolist(), costs[keep].tolist(), strict=True))
    reward = np.rint(benefit.ravel() * scale).astype(np.int64)
    active = allowed.ravel()
    spread = 1 + int(np.abs(reward).max()) + 4 * max((x[2] for x in edges), default=0)

    def evaluate(bias):
        labels = integer_min_cut(np.where(active, reward - bias, 0), edges)
        count = int(labels.sum())
        penalty = sum(cost for a, b, cost in edges if labels[a] != labels[b])
        return (abs(count - target), penalty - int(reward[labels].sum())), labels

    low, high = -spread, spread
    score, labels = min((evaluate(low), evaluate(high)), key=lambda item: item[0])
    while high - low > 1 and score[0]:
        bias = (low + high) // 2
        candidate_score, candidate = evaluate(bias)
        if candidate_score < score:
            score, labels = candidate_score, candidate
        if candidate.sum() > target:
            low = bias
        else:
            high = bias
    ranked = np.flatnonzero(active)
    ranked = ranked[np.argsort(-benefit.ravel()[ranked], kind="stable")]
    control = np.zeros_like(labels)
    control[ranked[:labels.sum()]] = True
    return labels.reshape(benefit.shape), control.reshape(benefit.shape)

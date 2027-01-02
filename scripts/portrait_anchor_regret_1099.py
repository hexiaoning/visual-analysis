"""Rank eligible portraits before considering compatible alternatives."""
import numpy as np
from portrait_cross_family_1098 import best_set


def features(screen, similarity):
    """Relative evidence, normalized within this input's eligible set."""
    rows = screen["rows"]
    ids = np.asarray(screen["eligible"], dtype=int)
    if (len(rows) != 25 or np.shape(similarity) != (25,) or ids.ndim != 1
            or len(set(ids)) != len(ids) or np.any((ids < 0) | (ids >= 25))):
        raise ValueError("expected the 25-member pool")
    raw = np.array([[r["eye"], r["train"], r["detector"], r["edge"], s]
                    for r, s in zip(rows, similarity)], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite input scores")
    if not len(ids):
        return np.empty((0, 17))
    x = raw[ids]
    center = np.median(x, axis=0)
    scale = np.maximum(np.median(abs(x-center), axis=0), [.005, .005, .01, .04, .02])
    z = np.clip((x-center)/scale, -3., 3.)
    group = (ids+3)//4
    return np.column_stack((z, abs(z), np.eye(7)[group]))


def fit(groups, penalty=1.):
    """Pairwise ridge regression. Each exposure has total weight one."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("positive penalty required")
    gram = np.eye(17)*penalty
    rhs = np.zeros(17)
    for screen, sim, quality in groups:
        x = features(screen, sim)
        q = np.asarray(quality, float)
        if q.shape != (25,) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("expected one reference hit fraction per candidate")
        if len(x) < 2:
            continue
        y = q[screen["eligible"]]
        x -= x.mean(0)
        gram += x.T@x/len(x)
        rhs += x.T@(y-y.mean())/len(x)
    return np.linalg.solve(gram, rhs)


def select(screen, similarity, weights=None):
    """Anchor on the best single result and extend only with near-tied alternatives."""
    x = features(screen, similarity)
    ids = screen["eligible"]
    if not len(ids):
        return []
    if weights is None:
        # Favor candidates without a severe deficit in any evidence channel.
        score = x[:, :5].min(1)+.25*x[:, :5].mean(1)
        tolerance = .25
    else:
        if np.shape(weights) != (17,) or not np.isfinite(weights).all():
            raise ValueError("invalid fitted ranking")
        score = x@weights
        tolerance = .025
    anchor = ids[int(score.argmax())]
    links = screen["links"]
    adjacent = {j if i == anchor else i for i, j in links if anchor in (i, j)}
    values = [None]*25
    for j, value in zip(ids, score):
        if j in adjacent and value >= score.max()-tolerance:
            values[j] = float(value)
    return [anchor]+best_set(values, links)
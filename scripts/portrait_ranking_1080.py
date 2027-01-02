"""Rank eligible single-photo hypotheses by within-set paired supervision."""
import numpy as np

from portrait_exposure_replay_1038 import choose


def design(rows):
    if len(rows) != 14:
        raise ValueError("expected the frozen 1079 candidate order")
    z = np.array([[r[k] for k in ("eye", "train", "detector", "edge")] for r in rows], float)
    if not np.isfinite(z).all():
        raise ValueError("non-finite scores")
    active = np.array([bool(r["clear"]) for r in rows]) & (z[:, :2].min(1) >= .55) & (z[:, 2] >= .32)
    # Standardize inside the image to avoid rewarding easier subjects.
    center = np.median(z, axis=0)
    delta = ((z-center)/np.maximum(z.std(0), [.004, .004, .02, .08])).clip(-3, 3)
    ids = np.arange(14)
    family = np.column_stack((ids >= 6, (ids >= 3) & (ids < 6),
                              (ids < 6) & (ids % 3 == 2), (ids >= 6) & (ids % 2 == 1)))
    features = np.hstack((delta, family, family*(center[2]-.5)*5, family*(center[3]-1)))
    return features, active


def fit(training):
    # Equal total weight per frame regardless of the number of eligible candidates.
    gram, rhs = np.eye(16)*2., np.zeros(16)
    count = 0
    for rows, hits in training:
        features, active = design(rows)
        y = np.asarray(hits, dtype=float)
        if y.shape != (14,) or not np.isfinite(y).all() or np.any((y < 0) | (y > 4)):
            raise ValueError("expected per-candidate reference counts")
        if active.sum() < 2:
            continue
        x = features[active]
        x -= x.mean(0)
        gram += x.T@x/len(x)
        rhs += x.T@(y[active]-y[active].mean())/len(x)
        count += 1
    if count < 2:
        raise ValueError("insufficient ranking groups")
    return np.linalg.solve(gram, rhs)


def rank(screening, weights):
    x, active = design(screening["rows"])
    w = np.asarray(weights, dtype=float)
    if w.shape != (16,) or not np.isfinite(w).all():
        raise ValueError("invalid ranker")
    return choose([float(v) if ok else None for v, ok in zip(x@w, active)], screening["links"])
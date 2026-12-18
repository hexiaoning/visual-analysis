"""Observation-conditioned weighting for equally sized sets of portrait proposals."""
from itertools import combinations

import cv2
import numpy as np

import portrait_shape_statistics as shape

COLUMNS = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def _features(raws):
    if any(raw.shape != (32, 32, 3) or raw.dtype != np.uint8 for raw in raws):
        raise ValueError('Expected 32px BGR observations')
    return shape._inputs(raws)


def fit(bank):
    """Estimate scale and correlations of prediction errors by leave-one-out."""
    photos, targets = bank
    n = len(photos)
    if (photos.dtype != np.uint8 or photos.shape != (n, 128, 128) or n < 48
            or np.shape(targets) != (n, 12) or not np.isfinite(targets).all()):
        raise ValueError('Expected measured training faces')
    x = _features([cv2.cvtColor(cv2.resize(q, (32, 32), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_GRAY2BGR) for q in photos])
    y = np.asarray(targets, float)[:, COLUMNS]
    # Unpenalized bias, kernel ridge on all remaining features.
    gram = shape._similarity(x, x)+.20*np.eye(n)
    block = np.ones((n+1, n+1))
    block[:n, :n] = gram
    block[n, n] = 0.
    inverse = np.linalg.solve(block, np.eye(n+1))
    weights = inverse[:, :n]@y
    errors = weights[:-1]/np.diag(inverse)[:n, None]
    covariance = errors.T@errors/n
    covariance = .62*covariance+.38*np.diag(covariance.diagonal())+np.eye(len(COLUMNS))*.09
    return x, weights, np.linalg.inv(covariance)


def measure(pic, infer):
    p = shape.locate(pic, infer)
    centers, u, v, scale = shape.frame(p)
    pupil = (p[96:]-centers).mean(0)/scale
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [np.rint(p[76:88]).astype('i')], 1)
    cv2.fillPoly(mask, [np.rint(p[88:96]).astype('i')], 2)
    if not (mask == 2).any() or not (mask == 1).any():
        raise ValueError('Unmeasurable lips')
    light = np.percentile(gray[mask == 2], 75)-np.median(gray[mask == 1])
    return np.r_[shape.measurements(p), pupil@u, pupil@v, light]


def choose(raw, estimates, graph, model):
    """Weight typical measurements while retaining an explicit worst-case term."""
    x, weights, precision = model
    expected = np.r_[shape._similarity(_features([raw]), x)[0], 1.]@weights
    y = np.asarray(estimates, float)
    if y.shape != (13, 9) or not np.isfinite(y).all():
        raise ValueError('Invalid candidate measurements')
    delta = y-expected
    penalties = np.einsum('ij,jk,ik->i', delta, precision, delta)/y.shape[1]
    eligible = [j for j, row in enumerate(graph['diagnostics']) if row['eligible']]
    adj = graph['edges']
    dist = np.asarray(graph['distances'])[eligible]
    density = np.exp(-np.minimum(penalties[eligible], 5.))
    density = .15/len(eligible)+.85*density/density.sum()

    def risk(ids):
        miss = dist[:, ids].min(axis=1)
        return .78*(density@miss)+.16*miss.max()+.06*np.mean(penalties[list(ids)])

    count = len(graph['old'])
    options = (ids for ids in combinations(eligible, count)
               if all(adj[i][j] for i, j in combinations(ids, 2)))
    result = min(options, key=risk)
    return dict(ids=sorted(result, key=lambda i: penalties[i]), expected=expected.tolist(),
                penalties=penalties.tolist())

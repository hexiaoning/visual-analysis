"""Estimate resolved structure independently of the generator's contrast."""
import cv2
import numpy as np


def features(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('Expected an aligned BGR8 face')
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)[144:448, 96:416].astype('f')
    mags = []
    for sigma in (.65, 1.3, 2.6, 5.2):
        g = cv2.GaussianBlur(y, (0, 0), sigma)
        mags.append(cv2.magnitude(cv2.Sobel(g, -1, 1, 0), cv2.Sobel(g, -1, 0, 1)))
    # Compare the same patches across scales. Discard the weakest half.
    tiles = np.array([cv2.resize(m*m, (10, 10), interpolation=cv2.INTER_AREA).ravel()
                      for m in mags])
    good = np.argsort(tiles[-1])[-50:]
    ratios = np.diff(np.log(tiles[:, good]+1.), axis=0)
    return np.percentile(ratios, [10, 50, 90], axis=1).ravel()


def calibrate(clean, blurred):
    a, b = (np.asarray(x, float) for x in (clean, blurred))
    if (a.ndim != 2 or a.shape[1] != 9 or len(a) < 2 or b.shape != a.shape
            or not np.isfinite([a, b]).all()):
        raise ValueError('Expected matched pairs of finite calibration features')
    mid = .5*(a.mean(0)+b.mean(0))
    z = np.vstack([a-a.mean(0), b-b.mean(0)])
    cov = z.T@z/len(z)
    axis = np.linalg.solve(cov+.01*np.eye(9), a.mean(0)-b.mean(0))
    if np.linalg.norm(axis) < 1.e-6:
        raise ValueError('Indistinguishable control groups')
    return mid, axis


def resolved(vector, calibration):
    mid, axis = calibration
    return bool((vector-mid)@axis > 0)


def select(record, good):
    """Maximum mutually distinct subset in a small proposal pool."""
    from itertools import combinations
    n = len(good)
    if n > 12 or any(len(record[k]) != n for k in ('eye', 'train', 'det')):
        raise ValueError('Expected at most twelve aligned hypotheses')
    valid = [j for j in range(n) if good[j] and record['det'][j] >= .32
             and min(record['eye'][j], record['train'][j]) >= .55]
    links = {tuple(sorted(pair)) for pair in record['links']}
    for size in range(len(valid), 0, -1):
        candidates = [s for s in combinations(valid, size)
                      if all(edge in links for edge in combinations(s, 2))]
        if candidates:
            return list(max(candidates, key=lambda s: sum(record['eye'][j]+record['train'][j]
                                                          for j in s)))
    return []

def filter_pool(raw, pics, calibration, detect):
    from portrait_aligned_novelty_1020 import distinct
    from portrait_echo_1008 import fit
    from portrait_retain_anchor import distinct_views

    if not 1 <= len(pics) <= 12:
        raise ValueError('Expected one to twelve predictions')
    good = [resolved(features(pic), calibration) for pic in pics]
    different = distinct_views(pics, raw)
    replay = [fit(raw, p) for p in pics]
    links = [[i, j] for i in range(len(pics)) for j in range(i+1, len(pics))
             if (i == 0 or good[i]) and good[j] and different(i, j) and distinct(pics[i], pics[j])]
    record = dict(links=links, good=good, det=[float(detect(p)) for p in pics],
                  eye=[r['eye'] for r in replay], train=[r['train'] for r in replay])
    record['ids'] = anchored(record, good)
    return record

def anchored(record, good):
    """Quality calibration screens additions only. Keep the verified input prior."""
    if not good or len(good) != len(record['eye']):
        raise ValueError('Expected one flag per proposal, prior first')
    if record['det'][0] < .32 or min(record['eye'][0], record['train'][0]) < .55:
        return select(record, good)
    neighbors = {max(i, j) for i, j in record['links'] if min(i, j) == 0}
    allowed = [True]+[v and j in neighbors for j, v in enumerate(good[1:], 1)]
    return select(record, allowed)
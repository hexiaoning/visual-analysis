"""Blend a ranked shape with sharp same-observation gradients via screened Poisson."""
import cv2
import numpy as np

from portrait_guided_phase import edge_strength
from portrait_register_1019 import correct
from portrait_phase_ensemble_1026 import local_detail, unsupported_texture
from portrait_reference_gate_1031 import filter_pool


def derivatives(y):
    return np.diff(y, axis=0), np.diff(y, axis=1)


def integrate(base, guide, weight, radius):
    """Minimize weighted gradient error plus attraction to the base luminance."""
    if (base.shape != guide.shape or base.shape != weight.shape or base.ndim != 2
            or min(base.shape) < 2 or any(n % 2 for n in base.shape)
            or not np.isfinite([base, guide, weight]).all() or not np.isfinite(radius)
            or radius <= 0 or weight.min() < 0 or weight.max() > 1):
        raise ValueError('Expected even finite image planes, unit weights and positive scale')
    dy, dx = derivatives(guide.astype('f')-base)
    dy *= .5*(weight[1:]+weight[:-1])
    dx *= .5*(weight[:, 1:]+weight[:, :-1])
    rhs = np.zeros(base.shape, 'f')
    rhs[1:] += dy
    rhs[:-1] -= dy
    rhs[:, 1:] += dx
    rhs[:, :-1] -= dx
    def spectrum(n):
        return 4*np.sin(np.pi*np.arange(n, dtype='f')/(2*n))**2
    denom = spectrum(len(base))[:, None]+spectrum(base.shape[1])[None, :]+1./radius**2
    return base+cv2.idct(cv2.dct(rhs)/denom)


def proposals(anchor, ranked):
    if np.array_equal(anchor, ranked):
        return [anchor]*4
    registered = correct(ranked, anchor)
    def gray(p):
        return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
    base = gray(ranked)
    pics = [anchor, ranked]
    for ref, radius in ((registered, 3.), (anchor, 2.)):
        y = gray(ref)
        def gradient(a):
            b = cv2.GaussianBlur(a, (0, 0), 2.)
            return np.stack([cv2.Sobel(b, -1, k, 1-k) for k in (0, 1)], -1)
        a, b = gradient(base), gradient(y)
        def avg(x):
            return cv2.boxFilter(x.sum(2), -1, (23, 23))
        similarity = avg(a*b)/np.sqrt((avg(a*a)+1.)*(avg(b*b)+1.))
        w = np.clip((similarity-.15)/.55, 0., 1.)
        result = integrate(base, y, w, radius)
        pics.append(np.clip(np.rint(ranked.astype('f')+(result-base)[..., None]),
                            0., 255.).astype('uint8'))
    return pics


def choose(raw, pics, calibration, detect):
    record = filter_pool(raw, pics, calibration, detect)
    detail = local_detail(pics[0])
    ok = [i for i in range(1, len(pics))
          if record['good'][i] and min(record['eye'][i], record['train'][i]) >= .55
          and record['det'][i] >= .32 and unsupported_texture(pics[0], pics[i]) <= 1.
          and np.all(local_detail(pics[i]) >= .9*detail)]
    return decide(pics, dict(record, eligible=ok, edge=[float(edge_strength(p)) for p in pics]))


def decide(pics, record):
    """Prefer the ranked shape after it passes the original quality checks."""
    ok = [j for j in record['eligible'] if not np.array_equal(pics[0], pics[j])]
    ids = [0] if (record['det'][0] >= .32 and
                  min(record['eye'][0], record['train'][0]) >= .55) else []
    if ok:
        best = max(ok, key=lambda j: record['eye'][j]+record['train'][j])
        if ids and [0, best] in record['links']:
            ids.append(best)
        else:
            ids = [best]
    return dict(record, ids=ids)


def infer(raw, predict_ranked, calibration, detect):
    anchor, ranked = predict_ranked(raw)
    pics = proposals(anchor, ranked)
    return pics, choose(raw, pics, calibration, detect)
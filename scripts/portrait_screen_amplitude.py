"""Estimate useful facial band amplitude from paired training crops."""
import numpy as np
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_screen_alternatives import luminance

AREA = np.s_[155:411, 128:384]


def features(image):
    _check(image)
    y = luminance(image)
    bands = [y] + [blur(y, s) for s in (.65, 1.4, 2.2, 4., 8., 16.)]
    energy = [float(np.sqrt(np.mean((p[AREA]-q[AREA])**2))) for p, q in zip(bands, bands[1:])]
    values = np.log(np.asarray(energy)+.15)
    return np.r_[values, values[:-1]-values[1:], np.mean(y[AREA])/255.]


def amplitude(image):
    y = luminance(image)
    z = (blur(y, .65)-blur(y, 2.2))[AREA]
    return float(np.sqrt(np.mean(z*z)))


def fit(pairs, ridge=8.):
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected positive regularization")
    examples = []
    for raw, base, reference in pairs:
        _check(reference)
        examples.append((np.r_[features(raw), features(base)],
                         np.log((amplitude(reference)+.1)/(amplitude(base)+.1))))
    if len(examples) < 2:
        raise ValueError("Insufficient paired images")
    x, y = map(np.asarray, zip(*examples))
    mean = x.mean(0)
    scale = np.maximum(x.std(0), .05)
    z = (x-mean)/scale
    weights = np.linalg.solve(z.T@z+ridge*np.eye(z.shape[1]), z.T@(y-y.mean()))/scale
    return np.r_[y.mean()-mean@weights, weights]


def correct(raw, base, weights):
    """Leave colour and low-frequency shading to the single-image solver."""
    x = np.r_[1., features(raw), features(base)]
    if weights.shape != x.shape or not np.isfinite(weights).all():
        raise ValueError("Expected fitted coefficients")
    gain = float(np.exp(np.clip(x@weights, np.log(.52), np.log(1.65))))
    y = luminance(base)
    correction = (gain-1.)*(y-blur(y, 3.2))
    return _bytes(base.astype(np.float32)+correction[..., None]), gain


def blend(base, prior):
    """Prefer generated detail where the visible edge orientations agree."""
    _check(base)
    _check(prior)
    x, y = luminance(base), luminance(prior)
    def mid(z):
        return blur(z, 2.5)-blur(z, 8.)
    a, b = mid(x), mid(y)
    confidence = blur(a*b, 7.) / np.sqrt((blur(a*a, 7.)+1.)*(blur(b*b, 7.)+1.))
    high = y-blur(y, 1.8)
    residual = x-blur(x, 1.8)
    gain = np.sqrt((blur(residual**2, 6.)+1.)/(blur(high**2, 6.)+1.))
    alpha = np.clip((confidence-.45)*.85, 0., .4)
    z = (np.clip(gain, .5, 1.5)*high-residual)*alpha
    return _bytes(base.astype(np.float32)+z[..., None])

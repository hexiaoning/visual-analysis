"""Fit signed edge profiles on native, unresampled portrait pairs."""
import cv2
import numpy as np

from portrait_sensor_fit_997 import training_targets

PROJECTION = np.random.default_rng(1000).normal(0., .35, (45, 128)).astype('f')


def features(gray, step=1, phase=0):
    if (gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 32
            or not 1 <= step <= 8 or not 0 <= phase < step*step):
        raise ValueError("Expected byte luminance and a valid sampling phase")
    sl = np.s_[phase//step::step, phase%step::step]
    f = gray.astype('f')
    sm = cv2.GaussianBlur(f, (0, 0), 1.25)
    u, v = [cv2.Sobel(sm, -1, i, 1-i, scale=.125)[sl] for i in (1, 0)]
    norm = np.sqrt(u*u+v*v+.04)
    u, v = u/norm, v/norm
    y, x = np.indices(gray.shape, dtype='f')[:, sl[0], sl[1]]
    a = []
    for offset in (-2., 0., 2.):
        for t in range(-7, 8):
            z = cv2.remap(f, x+t*u-offset*v, y+t*v+offset*u, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)
            a.append(z-f[sl])
    raw = np.stack(a, -1).reshape(-1, 45)
    scale = np.sqrt((raw*raw).mean(1, keepdims=True)+16.)
    return raw/scale, scale, sl


def design(x):
    p = x@PROJECTION
    return np.column_stack((x, np.tanh(p), np.abs(p)))


def moments(stack, seed):
    residual = training_targets(stack)
    x, scale, sl = features(stack[0], 5, seed % 25)
    # Fit both the conditional mean and profiles of the most detailed frame.
    frames = stack[0, ..., None].astype('f')+residual
    band = frames-cv2.GaussianBlur(frames, (0, 0), 1.3)
    energy = cv2.blur(band*band, (9, 9))[sl].reshape(-1, 4)
    r = residual[sl].reshape(-1, 4)
    choice = r[np.arange(len(x)), energy.argmax(1)]
    targets = np.column_stack((r.mean(1), choice, r.min(1), r.max(1)))
    a = design(x).astype(float)
    return a.T@a, a.T@np.clip(targets/scale, -3., 3.)


def predict(gray, weights):
    if weights.shape != (301, 4) or not np.isfinite(weights).all():
        raise ValueError("Invalid profile regression")
    x, scale, _ = features(gray)
    pred = np.empty((len(x), 4), 'f')
    for j in range(0, len(x), 8192):
        sl = slice(j, j+8192)
        pred[sl] = (design(x[sl])@weights)*scale[sl]
    out = pred.reshape(*gray.shape, 4).clip(-42., 42.)
    # Remove broad changes of illumination from the two intensity envelopes.
    out[..., 2:] -= cv2.GaussianBlur(out[..., 2:], (0, 0), 3.)
    return out
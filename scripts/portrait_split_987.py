"""Two short views constrained to reproduce one measured long exposure."""
import cv2
import numpy as np

from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_kernel_960 import rank
from portrait_retain_anchor import distinct_views


def shift(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (512, 512),
                          borderMode=cv2.BORDER_REFLECT_101)


def split(source, dx, dy):
    """Estimate a signed component in camera coordinates, then register the endpoints."""
    if (source.shape != (512, 512, 3) or source.dtype != np.uint8
            or not np.isfinite([dx, dy]).all() or np.hypot(dx, dy) > 16):
        raise ValueError("Expected an aligned crop and bounded half displacement")
    y = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f')
    raw = source.astype('f')
    limit = np.minimum(raw, 255.-raw).min(2)
    delta = np.zeros_like(y)
    for _ in range(8):
        # In registered coordinates the two endpoints share most structure.
        # Project toward that constraint while retaining part of their residual.
        a, b = y+delta, y-delta
        correction = .25*(shift(b, 2*dx, 2*dy)-a+b-shift(a, -2*dx, -2*dy))
        delta += .8*correction
        delta = cv2.GaussianBlur(delta, (3, 3), .48)
        delta = np.clip(delta, -limit, limit)
    d = np.rint(delta)[..., None]
    first, second = (raw+d).astype('uint8'), (raw-d).astype('uint8')
    return first, second, shift(first, -dx, -dy), shift(second, dx, dy)


def candidates(source):
    specs = rank(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f'))[:2]
    estimates = []
    for length, angle, _ in specs:
        angle = np.deg2rad(angle)
        # Match variance of a uniform line exposure with two equally weighted atoms.
        radius = length/np.sqrt(12.)
        _, _, a, b = split(source, radius*np.cos(angle), radius*np.sin(angle))
        estimates.extend([a, b])
    center = cv2.addWeighted(estimates[0], .5, estimates[1], .5, 0.)
    pics = np.stack([source, center, *estimates])
    feature = measured_features(pics, np.ones((512, 512), 'f'))
    fit = feature@feature[0]
    edges = [float(edge_strength(p)) for p in pics]
    different = distinct_views(pics, source)
    ids = [1]
    for i, spec in enumerate(specs):
        pair = [2+2*i, 3+2*i]
        if (spec[2] >= .12 and all(fit[j] >= .55 and edges[j] >= edges[0] for j in pair)
                and different(*pair)):
            ids = pair
            break
    rms = np.sqrt(np.mean((center.astype('f')-source)**2))
    return pics, dict(ids=ids, rms=float(rms), edge=edges, fit=fit.tolist(), specs=specs)
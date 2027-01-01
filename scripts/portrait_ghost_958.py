"""Blind separation of two equally weighted exposures with locally varying drift."""
import cv2
import numpy as np

from portrait_equal_exposure import _offset
from portrait_screen_hypotheses import _check


def displacement(image, dx, dy):
    """Estimate the local separation between two repeated edges near a global peak."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    band = cv2.GaussianBlur(gray, (0, 0), 1.) - cv2.GaussianBlur(gray, (0, 0), 5.)
    band /= np.sqrt(1. + cv2.GaussianBlur(band*band, (0, 0), 7.))
    buf = cv2.copyMakeBorder(band, 128, 128, 128, 128, cv2.BORDER_REFLECT_101)
    yy, xx = np.mgrid[-7:8, -7:8]
    penalty = .0015*(xx*xx+yy*yy)
    result = np.empty((16, 16, 2), 'f')
    for j in range(16):
        for i in range(16):
            x, y = 144+32*i, 144+32*j
            patch = buf[y-32:y+32, x-32:x+32]
            scores = -penalty
            for sign in (-1, 1):
                u, v = x+sign*dx, y+sign*dy
                area = buf[v-39:v+39, u-39:u+39]
                match = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
                scores = scores+.5*match[::sign, ::sign]
            b, a = np.unravel_index(scores.argmax(), scores.shape)
            result[j, i] = (dx+a-7, dy+b-7)
    return cv2.resize(cv2.GaussianBlur(result, (3, 3), .65), (512, 512))


def split(image, flow):
    """Use a damped two-sided inverse of the shift average on the detail bands."""
    _check(image)
    if flow.shape != (512, 512, 2) or not np.isfinite(flow).all():
        raise ValueError("Invalid displacement")
    y, x = np.mgrid[:512, :512].astype('f')
    grid = np.stack((x, y), 2)
    src = image.astype('f')
    detail = src-cv2.GaussianBlur(src, (0, 0), 14.)

    def average(z):
        return cv2.GaussianBlur(z.mean(2), (0, 0), 4.)

    def inverse(sign):
        m = (grid+sign*flow).astype('f')
        shifted = detail
        delta = np.zeros_like(detail)
        for k in range(3):
            shifted = cv2.remap(shifted, m, None, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
            if k == 0:
                corr = 2.*average(shifted*detail)/(1.+average(shifted**2+detail**2))
            delta += (-.48)**k*shifted
        return delta, np.maximum(0., corr)

    plus, p = inverse(1.)
    minus, n = inverse(-1.)
    gain = np.clip(2.2*np.maximum(p, n), 0., 1.)[..., None]
    owner = np.tanh(3.5*(p-n))[..., None]
    delta = .66*owner*detail + .64*gain*(plus-minus)
    room = np.minimum(src, 255.-src)
    delta = np.clip(np.rint(delta), -room, room)
    return np.stack([src+delta, src-delta]).astype(np.uint8)


def propose(image):
    _check(image)
    dx, dy, strength = _offset(image)
    if strength < .10:
        return ()
    return split(image, displacement(image, dx, dy))


def distinct_pair(raw, a, b):
    """Reject differences explained by filtering the observation itself.

    Regressing one residual on the other would always allow coefficient -1
    for an exact decomposition of an equal exposure, including true frames.
    """
    from portrait_scale_residual import describe, _error
    from portrait_shutter_detail import different
    base = describe(raw, np.zeros_like(raw))
    ea = _error(base, describe(a, raw))
    eb = _error(base, describe(b, raw))
    return bool(np.count_nonzero(np.minimum(ea, eb) >= 2.) >= 2
                and different(a, b) and different(b, a))


def choose(raw):
    """Single blended input; prefer the local inverse, then the global split."""
    from portrait_equal_exposure import _split
    local = propose(raw)
    if not len(local):
        return ()
    if distinct_pair(raw, *local):
        return tuple(local)
    dx, dy, _ = _offset(raw)
    fallback = _split(raw, dx, dy)
    return fallback if distinct_pair(raw, *fallback) else ()
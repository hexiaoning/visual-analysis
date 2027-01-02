"""Complementary contour decompositions of a single aligned observation."""
import cv2
import numpy as np


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def transition(y, radius):
    """Estimate local two-level endpoints from conditional luminance moments."""
    mean = blur(y, radius)
    spread = np.sqrt(np.maximum(blur(y*y, radius)-mean*mean, 0.)+4.)
    bright = .5+.5*np.tanh((y-mean)/spread*2.)
    w = np.clip(blur(bright, radius), .01, .99)
    high = blur(bright*y, radius)/w
    low = blur((1-bright)*y, radius)/(1-w)
    span = np.maximum(high-low, 0.)
    t = np.clip((y-low)/(span+.001), 0., 1.)
    # The maximal symmetric displacement within the estimated interval.
    amp = span*np.minimum(t, 1.-t)
    return amp, t


def split(center, change):
    """Bound each color channel jointly so the pair averages exactly to center."""
    x = center.astype('int16')
    limit = np.minimum(x, 255-x).min(2)
    q = np.clip(np.rint(change), -limit, limit).astype('int16')[..., None]
    return np.stack((x+q, x-q)).astype('uint8')


def generate(raw, center, valid, *, strength=1.):
    if (raw.shape != (512, 512, 3) or center.shape != raw.shape or
            raw.dtype != np.uint8 or center.dtype != np.uint8 or
            valid.shape != raw.shape[:2] or not np.isfinite(valid).all()
            or not 0 < strength <= 2.):
        raise ValueError("expected supported 512px BGR8 and bounded strength")
    y = blur(cv2.cvtColor(raw.astype('f'), cv2.COLOR_BGR2GRAY), 1.1)
    v, u = np.indices(y.shape, dtype='f')
    face = np.clip(2.-((u-256)/157)**2-((v-280)/155)**2, 0., 1.)
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    weight = face*np.minimum(1., support/24.)
    # Reverse the order of edge appearance between the eyes and lower face.
    rows = np.tanh((v-274)/16.)
    dx, dy = [cv2.Sobel(blur(y, 3.), -1, i, 1-i, scale=.125) for i in (1, 0)]
    mag = np.sqrt(.1+dx*dx+dy*dy)
    modes = [rows, rows*dy/mag, np.tanh((v-238)/6.)*dy/mag]
    result = []
    for radius in (6., 12.):
        amp, _ = transition(y, radius)
        for field in modes:
            change = blur(np.minimum(36., amp*strength)*field, .85)*weight
            result.extend(split(center, change))
    return np.stack(result)


def triplets(raw, valid):
    """Three changes from two contour fields whose integer sum is exactly zero."""
    # Use centered pairs only as basis vectors. Opposite changes alone are
    # linearly dependent and can be rejected by the signed duplicate test.
    basis = generate(raw, raw, valid, strength=1.9)[::2, :, :, 0].astype('f')-raw[..., 0]
    x = raw.astype('int16')
    limit = np.minimum(x, 255-x).min(2)
    outputs = []
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5), (3, 5)):
        u = basis[a]
        v = -.5*u+.8660254*basis[b]
        scale = np.minimum(1., limit/np.maximum(1., np.maximum.reduce([abs(u), abs(v), abs(u+v)])))
        first = np.rint(u*scale).astype('int16')
        second = np.rint(v*scale).astype('int16')
        second = np.clip(second, np.maximum(-limit, -limit-first), np.minimum(limit, limit-first))
        outputs.extend([x+d[..., None] for d in (first, second, -first-second)])
    return np.stack(outputs).astype('uint8')


def stable_pair(screen):
    """Choose among already validated pairs by weakest regional replay."""
    rows = screen['rows']
    if not screen['links']:
        return list(screen['ids'])
    def score(pair):
        i, j = pair
        if not 0 <= i < j < len(rows):
            raise ValueError("invalid link")
        values = [min(rows[k][name] for k in pair) for name in ('train', 'eye')]
        if not np.isfinite(values).all():
            raise ValueError("invalid replay")
        return tuple(values)
    return list(max(screen['links'], key=score))
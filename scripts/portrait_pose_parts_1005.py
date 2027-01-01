"""Pose-relative feature windows and landmark-conditioned rendering."""
import cv2
import numpy as np


def regions(points):
    p = np.asarray(points, dtype='f')
    if p.shape != (5, 2) or not np.isfinite(p).all():
        raise ValueError("Expected five finite landmarks")
    axis = p[1]-p[0]
    dist = np.linalg.norm(axis)
    if not 40 < dist < 220:
        raise ValueError("Invalid eye distance")
    axis /= dist
    normal = np.array([-axis[1], axis[0]])
    span = np.clip(dist, 90., 165.)
    centers = [p[0], p[1], p[2], p[3:].mean(0)]
    radii = [(.36, .21), (.36, .21), (.34, .22), (.51, .23)]
    v, u = np.indices((512, 512), dtype='f')
    result = []
    for (x, y), (rx, ry) in zip(centers, radii):
        a = ((u-x)*axis[0]+(v-y)*axis[1])/(rx*span)
        b = ((u-x)*normal[0]+(v-y)*normal[1])/(ry*span)
        result.append(a*a+b*b)
    return np.stack(result)


def warp(prior, source, target):
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError("Expected aligned BGR bytes")
    a, b = np.asarray(source, dtype='f'), np.asarray(target, dtype='f')
    if a.shape != (5, 2) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("Expected two sets of landmarks")
    delta = a-b
    delta *= np.minimum(1., 30./np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.))
    def basis(d):
        return np.exp(-np.sum(d*d, -1)/(2*48.**2))
    w = np.linalg.solve(basis(b[:, None]-b[None])+.16*np.eye(5), delta)
    y, x = np.indices((512, 512), dtype='f')
    flow = sum(basis(np.stack((x-u, y-v), -1))[..., None]*z for (u, v), z in zip(b, w))
    uv = np.stack([x, y], -1)+flow
    return cv2.remap(prior, uv.astype('f'), None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def render(anchor, prior, source, target):
    aligned = warp(prior, source, target)
    # Retain broad illumination from the observation. Fade out at feature margins.
    window = np.clip((2.25-regions(target).min(0))/1.55, 0., 1.)
    d = aligned.astype('f')-anchor
    tone = cv2.GaussianBlur(d, (0, 0), 10.)
    shapes = d-tone
    fine = d-cv2.GaussianBlur(d, (0, 0), 1.6)
    base = anchor.astype('f')
    return [np.rint(base+window[..., None]*v).clip(0, 255).astype('uint8')
            for v in (.25*shapes+.30*fine, shapes)]
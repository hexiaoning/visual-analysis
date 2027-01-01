"""Curve-constrained single-image prior registration, using WFLW geometry."""
import cv2
import numpy as np

from portrait_pose_parts_1005 import regions


def landmarks(p):
    p = np.asarray(p, dtype='f')
    if p.shape != (98, 2) or not np.isfinite(p).all():
        raise ValueError("Expected 98 finite WFLW landmarks")
    return np.stack((p[60:68].mean(0), p[68:76].mean(0),
                     p[55:60].mean(0), p[76], p[82]))


def field(source, target):
    """Regularized inverse map. Bound its slope to avoid local foldovers."""
    for p in (source, target):
        landmarks(p)
    a, b = [np.asarray(p, dtype='f')[51:96] for p in (source, target)]
    delta = a-b
    delta *= np.minimum(1., 32./np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.))

    def kernel(r2):
        return np.exp(-r2/(2*34.**2))+.25*np.exp(-r2/(2*12.**2))

    k = kernel(np.sum((b[:, None]-b[None])**2, axis=-1))
    w = np.linalg.solve(k+.22*np.eye(len(b)), delta).astype('f')
    y, x = np.indices((128, 128), dtype='f')*4+1.5
    basis = kernel((x[..., None]-b[:, 0])**2+(y[..., None]-b[:, 1])**2)
    flow = cv2.resize(basis@w, (512, 512), interpolation=cv2.INTER_CUBIC)
    slopes = [float(np.linalg.norm(np.diff(flow, axis=i), axis=2).max()) for i in (0, 1)]
    flow *= min(1., .8/max(1.e-6, np.hypot(*slopes)))
    return flow


def warp(pic, source, target):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected an aligned portrait")
    y, x = np.indices((512, 512), dtype='f')
    coords = np.stack((x, y), -1)+field(source, target)
    return cv2.remap(pic, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def render(anchor, prior, source, target):
    aligned = warp(prior, source, target)
    window = np.clip((2.25-regions(landmarks(target)).min(0))/1.55, 0., 1.)
    base = anchor.astype('f')
    d = aligned.astype('f')-base
    shapes = d-cv2.GaussianBlur(d, (0, 0), 10.)
    fine = d-cv2.GaussianBlur(d, (0, 0), 1.6)
    return [np.rint(base+window[..., None]*v).clip(0, 255).astype('uint8')
            for v in (.25*shapes+.30*fine, shapes)]
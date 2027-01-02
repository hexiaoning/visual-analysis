"""Estimate depth-dependent parallax from replay of a single portrait prior."""
import cv2
import numpy as np

from portrait_display_probes_1115 import gray, byte
from portrait_rotational_exposure_1105 import motion, shutter
from portrait_shutter_consistency_1118 import estimate


def fit(raw, prior, valid, initial):
    """Robust Gauss-Newton fit of seven-sample motion and prior registration."""
    if (raw.shape != (512, 512) or prior.shape != raw.shape or valid.shape != raw.shape
            or initial.shape != (2,) or not np.isfinite(initial).all()
            or not np.isfinite([raw, prior, valid]).all()):
        raise ValueError('invalid observations')
    y, x = np.mgrid[160:414:4, 115:398:4].astype('f')
    keep = cv2.erode((valid >= .999).astype('uint8'), np.ones((41, 41), 'uint8'))
    use = keep[y.astype(int), x.astype(int)] > 0
    if use.sum() < 256:
        raise ValueError('insufficient valid observations')
    x, y = x[use], y[use]
    basis = np.stack([motion(x-256, y-283, e) for e in np.eye(6, dtype='f')], -1)
    times = np.linspace(-.5, .5, 7, dtype='f')
    design = basis[None]*times[:, None, None, None]
    shift = np.broadcast_to(np.eye(2, dtype='f'), design.shape[:-1]+(2,))
    design = np.concatenate([design, shift], -1)
    coords = np.stack([x, y], -1)
    start = np.r_[initial, np.zeros(6)].astype('f')
    p = start.copy()
    limits = np.float32([64, 64, 48, 48, 19, 14, 12, 12])
    for sigma in (6., 3., 1.6):
        def band(a):
            return cv2.GaussianBlur(a, (0, 0), sigma)-cv2.GaussianBlur(a, (0, 0), 18.)
        target = band(raw)[y.astype(int), x.astype(int)]
        b = band(prior)
        volume = np.stack([b, *[cv2.Sobel(b, -1, i, 1-i, scale=.125)
                                for i in (1, 0)]], -1)
        penalty = len(x)*np.float32([1/16, 1/16, 1/18, 1/18, 1/9, 1/7, 1/6, 1/6])**2
        for _ in range(7):
            grid = coords + design @ p
            values = cv2.remap(volume, grid, None, cv2.INTER_LINEAR)
            pred = values[..., 0].mean(0)
            residual = target-pred
            jac = np.einsum('tni,tnij->nj', values[..., 1:], design)/7.
            weights = 1./np.sqrt(1.+(residual/6.)**2)
            h = jac.T*weights
            step = np.linalg.solve(h@jac+np.diag(penalty), h@residual-penalty*(p-start))
            p = np.clip(p+.8*np.clip(step, -6., 6.), -limits, limits)
    return p


def generate(raw, prior, valid):
    if (raw.shape != (512, 512, 3) or prior.shape != raw.shape or
            prior.dtype != np.uint8 or raw.dtype != np.uint8 or
            valid.shape != raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError('invalid portrait')
    a, b = gray(raw), gray(prior)
    y, x = np.indices(a.shape, dtype='f')
    out = [prior]
    params = []
    support = np.clip(cv2.distanceTransform((valid >= .999).astype('uint8'),
                                          cv2.DIST_L2, 5)/24., 0., 1.)
    for v in estimate(raw, valid, count=2)[:, :2]:
        p = fit(a, b, valid, v*6/7)
        params.append(p.tolist())
        flow = motion(x-256, y-283, p[:6])
        op = shutter(cv2.resize(flow, (256, 256))*.5)
        adj = op.T.tocsr()
        def shrink(z):
            return cv2.resize(z, (256, 256), interpolation=cv2.INTER_AREA).ravel()
        def warp(z, u, w):
            return cv2.remap(z, x+u, y+w, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
        aligned = warp(b, p[6], p[7])
        seed = shrink(aligned)
        obs = shrink(a)
        weights = shrink(support)
        norm = np.maximum(adj@weights, .3)
        z = seed.copy()
        for _ in range(16):
            z += .85*(adj@(weights*(obs-op@z)))/norm+.065*(seed-z)
        low = cv2.resize((z-seed).reshape(256, 256), a.shape, interpolation=cv2.INTER_CUBIC)
        center = aligned+low
        rel = flow-np.median(flow[194:409:8, 136:377:8], axis=(0, 1))
        for t in (0., -.5, .5):
            q = warp(center, t*rel[..., 0], t*rel[..., 1])
            out.append(byte(raw.astype('f')+((q-a)*support)[..., None]))
        # Measured shading, borrowing only the recovered edge band.
        high = center-cv2.GaussianBlur(center, (0, 0), 3.)
        base = cv2.GaussianBlur(a, (0, 0), 3.)
        out.append(byte(raw.astype('f')+((base+high-a)*support)[..., None]))
    return np.stack(out), params
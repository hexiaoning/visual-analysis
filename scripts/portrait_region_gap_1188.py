"""Fit three ordered edge profiles from aligned exposure bursts, then use one image."""
import cv2
import numpy as np


def gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected a 512px aligned BGR8 crop")
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def blur(y, sigma):
    return cv2.GaussianBlur(y, (0, 0), sigma)


def profiles(pic):
    y = gray(pic)
    base = blur(y, 9)
    scale = np.sqrt(blur((y-base)**2, 7)+16)
    g = blur(y, 2.5)
    dx, dy = (cv2.Sobel(g, -1, a, 1-a, scale=.125) for a in (1, 0))
    length = np.sqrt(dx*dx+dy*dy+.25)
    nx, ny = dx/length, dy/length
    v, u = np.indices(y.shape, dtype='f')
    cols = [np.ones_like(y)]
    for a in (-12, -7, -4, -2, -1, 0, 1, 2, 4, 7, 12):
        p = cv2.remap(y, u+a*nx, v+a*ny, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
        cols.append((p-base)/scale)
    for sigma in (.7, 1.5, 3., 5.):
        cols.append((blur(y, sigma)-base)/scale)
    strength = np.clip(length/scale, 0, .6)
    features = np.stack(cols+[q*strength for q in cols], -1)
    return features, scale, nx, ny


def fit(examples):
    xx = np.zeros((32, 32))
    xy = np.zeros((32, 3))
    for raw, refs, valid in examples:
        if (refs.shape != (7, 512, 512, 3) or valid.shape != raw.shape[:2]
                or valid.dtype != bool):
            raise ValueError("Expected seven registered frames and a joint mask")
        x, scale, _, _ = profiles(raw)
        mask = cv2.erode(valid.astype('uint8'), np.ones((49,49),'uint8')).astype(bool)
        mask[:96] = mask[448:] = False
        mask[:, :80] = mask[:, 432:] = False
        target = []
        for ref in refs:
            y = gray(ref)
            target.append(((y-blur(y,9))/scale)[mask])
        # Trim either extreme so a single highlight cannot define an endpoint.
        z = np.sort(np.stack(target, 1), axis=1)[:, [1,3,5]]
        a = x[mask].astype(float)
        xx += a.T@a
        xy += a.T@z
    if xx[0,0] < 100:
        raise ValueError("Insufficient observed training support")
    return np.linalg.solve(xx+np.eye(32)*(.0001*xx[0,0]), xy).astype('f')


def generate(raw, weights):
    if weights.shape != (32,3) or not np.isfinite(weights).all():
        raise ValueError("Invalid profile bank")
    x, scale, nx, ny = profiles(raw)
    y = gray(raw)
    lo, mid, hi = np.moveaxis(np.sort(x@weights, axis=-1), -1, 0)
    out = []
    for side in (np.zeros_like(y), nx, -nx, ny, -ny):
        pred = mid+np.maximum(side,0)*(hi-mid)+np.minimum(side,0)*(mid-lo)
        residual = np.clip(pred*scale-(y-blur(y,9)), -2*scale, 2*scale)
        out.append(np.clip(np.rint(raw.astype('f')+(residual-blur(residual,9))[...,None]),0,255).astype('u1'))
    return np.stack(out)


def relight(pic):
    """Compare channel-robust illumination and optional small-highlight suppression."""
    gray(pic)
    a = blur(pic.astype('f'), 1.8)
    result = []
    for y in (a.max(2), np.median(a, axis=2)):
        base = blur(y, 15.)
        sigma = np.sqrt(blur((y-base)**2, 15.)+36.)
        roi = base[205:395, 150:362]
        low = 136.+.55*(base-np.median(roi))
        for suppress in (False,True):
            diff = y-base
            if suppress:
                diff = np.minimum(diff, .8*sigma)
            v = low+31.*np.tanh(diff/sigma)
            result.append(np.clip(np.rint(v[...,None]+.08*(a-y[...,None])),0,255).astype('u1'))
    return np.stack(result)
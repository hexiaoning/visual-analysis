"""Regress signed, registered detail from local gradients and shutter predictions."""
import cv2
import numpy as np

from portrait_phase_gain_963 import components, bands
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def design(mid, delta, step):
    """Construct an odd response in the predicted time direction."""
    parts = []
    scale = np.sqrt(smooth(delta.sum(2)**2, 6.)+1.)
    for k, sigma in enumerate((.75, 1.8, 4., 8.)):
        g = smooth(mid, sigma)
        gx, gy = [cv2.Sobel(g, -1, j, 1-j, scale=.125) for j in (1, 0)]
        local = delta[:, :, k]
        dx, dy = [cv2.Sobel(local, -1, j, 1-j, scale=.125) for j in (1, 0)]
        r = sigma*2.
        norm = smooth(gx*gx+gy*gy, r)+.05
        # Project the temporal residual onto local spatial edge directions.
        a = smooth(step*gx, r)/norm
        b = smooth(step*gy, r)/norm
        parts.extend((local, sigma*dx, sigma*dy, gx*a, gy*b, gx*b+gy*a,
                      local*np.log1p(norm), local*np.log(scale)))
    return np.stack(parts, 2)/scale[..., None], scale


def target(refs, guide):
    """Resolve time reversal by a local dot product on the training frames only."""
    y = bands((refs[3].astype('f')-refs[0])*.5).sum(2)
    dot = smooth(y*guide, 12.)
    return np.where(dot >= 0., y, -y)


def example(source, refs, model):
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError("Four registered short exposures required")
    center, delta, *_ = components(source, model)
    mid = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    guide = delta.sum(2)
    x, scale = design(mid, delta, guide)
    y = target(refs, guide)/scale
    roi = np.s_[144:432:5, 112:400:5]
    return x[roi].reshape(-1, x.shape[2]), y[roi].ravel()


def fit(x, y):
    if (x.ndim != 2 or x.shape[1] != 32 or y.shape != (len(x),)
            or len(x) < 32 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid local motion samples")
    x = x.astype(float)
    w = np.ones(len(x))
    for _ in range(4):
        z = x.T*w
        beta = np.linalg.solve(z@x+np.eye(32)*len(x)*.0004, z@y)
        w = np.minimum(1., 2./np.maximum(.001, np.abs(x@beta-y)))
    return dict(beta=beta.astype('f'))


def pair(center, prediction, strength):
    limited = np.rint(48.*np.tanh(prediction*strength/48.))
    radius = np.minimum(center, 255-center).min(2).astype('f')
    step = np.clip(limited, -radius, radius)[..., None]
    return np.stack([center-step, center+step]).astype(np.uint8)


def candidates(source, model, calibration):
    center, delta, _, _, rms, axis = components(source, model)
    mid = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    x, scale = design(mid, delta, delta.sum(2))
    pred = (x@calibration['beta'])*scale
    pics = np.stack([source, center, *pair(center, pred, 1.), *pair(center, pred, 1.8)])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    sim = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    distinct = distinct_views(pics, source)
    ids = [1]
    for j in (2, 3, 4, 5):
        if (sim[j] >= .55 and .9*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, k) for k in ids)):
            ids.append(j)
    return pics, dict(ids=ids, fit=sim.tolist(), edge=sharp, rms=rms, axis=axis)
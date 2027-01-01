"""Fuse per-region motion hypotheses while synchronizing time across a face."""
from itertools import product

import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint
from portrait_branches import measured_features
from portrait_directional_pair import hypotheses
from portrait_guided_phase import edge_strength
from portrait_motion_inverse import structural_band, offset, translate
from portrait_retain_anchor import distinct_views


def synchronize(residual, reliability):
    """Find locally coherent axis reversals and penalize switches across space."""
    if (residual.shape != (4, 4, 192, 192) or reliability.shape != (4,)
            or not np.isfinite(residual).all() or not np.isfinite(reliability).all()):
        raise ValueError("Expected four directions with four temporal samples")
    delta = residual[:, 3]-residual[:, 0]
    confidence = np.clip(reliability, 0., 1.)**2
    weighted = delta*confidence[:, None, None]
    signs = np.array([(1., *s) for s in product((-1., 1.), repeat=3)], 'f')
    signal = (signs@weighted.reshape(4, -1)).reshape(8, 192, 192)
    energy = np.stack([cv2.GaussianBlur(s*s, (0, 0), 13.) for s in signal])
    global_score = energy[:, 52:162, 36:156].mean((1, 2))
    norm = max(1., float(global_score.max()))
    scores = energy+.35*global_score[:, None, None]
    scores -= scores.max(0)
    mass = np.exp(scores/(.08*norm+.08*energy.max(0)+1.))
    mass /= mass.sum(0)
    polarity = (signs.T@mass.reshape(8, -1)).reshape(4, 192, 192)
    support = np.stack([cv2.GaussianBlur(d*d, (0, 0), 9.) for d in delta])
    weights = np.sqrt(support+1.)*confidence[:, None, None]
    weights /= np.maximum(.01, weights.sum(0))
    mean = (residual+residual[:, ::-1])*.5
    odd = (residual-residual[:, ::-1])*.5
    aligned = mean+odd*polarity[:, None]
    return (aligned*weights[:, None]).sum(0).astype('f')


def render(raw, center, delta):
    """Move fine texture with the estimated phase, then correct broad luminance."""
    mag = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
    guide = np.rint(raw.astype('f')+mag[..., None]).clip(0, 255).astype(np.uint8)
    guide = translate(guide, -np.asarray(offset(structural_band(raw), structural_band(guide))))
    def gray(pic):
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(
        gray(guide), gray(center), None)
    flow = cv2.GaussianBlur(flow, (0, 0), 4.).clip(-12., 12.)
    y, x = np.mgrid[:512, :512].astype('f')
    warped = cv2.remap(center, np.stack([x, y], 2)+flow, None,
                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    correction = gray(guide).astype('f')-gray(warped)
    correction = cv2.GaussianBlur(correction, (0, 0), 1.2)
    out = warped.astype('f')+.82*correction[..., None]
    return np.rint(out).clip(0, 255).astype(np.uint8)


def candidates(raw, model, *, strongest=False):
    axes = hypotheses(raw, model)
    phase = (axes[0][1] if strongest else
             synchronize(np.stack([a[1] for a in axes]), np.array([a[2] for a in axes])))
    center, _, rms = restore_midpoint(raw)
    pics = np.stack([raw, center, *(render(raw, center, p) for p in phase)])
    f = measured_features(pics, np.ones((512, 512), 'f'))
    fit = f@f[0]
    edge = [float(edge_strength(q)) for q in pics]
    diff = distinct_views(pics, raw)
    ids = [1]
    for j in (2, 5, 3, 4):
        if fit[j] >= .55 and edge[j] >= .9*edge[1] and all(diff(j, i) for i in ids):
            ids.append(j)
    return pics, dict(ids=ids, fit=fit.tolist(), edge=edge, rms=rms,
                      axes=[[a, b, c] for a, _, b, c in axes])
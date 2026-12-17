"""Complete missing combinations of eyes, nose and mouth from a single anatomical sweep."""
from itertools import product

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_region_medoid as regions


def recipes(distances, count=8):
    """Fill uncovered cells without spending a second slot on an equivalent render."""
    g = np.asarray(distances, dtype=np.float64)
    if (g.ndim != 3 or g.shape[0] != 3 or not 1 <= g.shape[1] <= 9
            or g.shape[1] != g.shape[2] or not np.isfinite(g).all() or g.min() < 0
            or not np.array_equal(g, g.transpose(0, 2, 1)) or g.diagonal(axis1=1, axis2=2).any()):
        raise ValueError("Expected three symmetric distances on one to nine pictures")
    n = g.shape[1]
    states = np.array(list(product(range(n), repeat=3)))
    # Give equal weight to each feature's observed range. Penalize combinations
    # in which all three features depart from the baseline at once.
    scale = g.max(axis=(1, 2), keepdims=True)
    g = g/np.maximum(.05, scale)
    nearest = np.max(np.stack([a[k] for a, k in zip(g, states.T)]), axis=0).min(axis=1)
    drift = np.stack([a[0, k] for a, k in zip(g, states.T)])
    priority = 1./(1.+drift.mean(axis=0))
    chosen = []
    for _ in range(count):
        j = int(np.argmax(nearest*priority))
        if nearest[j] < .05:
            break
        picked = states[j]
        chosen.append(tuple(map(int, picked)))
        gaps = np.stack([a[k, col] for a, k, col in zip(g, picked, states.T)])
        nearest = np.minimum(nearest, gaps.max(axis=0))
    return chosen


def _join(above, below, y):
    """Locate a smooth seam in the lowest mismatch part of each column."""
    a = above[y-14:y+15].astype(np.float32)
    b = below[y-14:y+15].astype(np.float32)
    gap = np.abs(a-b).mean(axis=2)
    rows = np.arange(-14, 15, dtype=np.float32)[:, None]
    cost = cv2.GaussianBlur(gap, (0, 0), 5., sigmaY=2.)+.04*rows**2
    path = rows[cost.argmin(axis=0), 0][None]
    path = cv2.GaussianBlur(path, (0, 0), 7.)
    u = np.clip(.5+(rows-path)/12., 0., 1.)[:, :, None]
    return np.rint(a+(b-a)*u*u*(3.-2.*u)).astype(np.uint8)


def assemble(pictures, recipe):
    eyes, nose, mouth = (pictures[i] for i in recipe)
    out = eyes.copy()
    out[257:286] = _join(eyes, nose, 271)
    out[286:318] = nose[286:318]
    out[318:347] = _join(nose, mouth, 332)
    out[347:] = mouth[347:]
    return out


def proposals(raw, pictures, errors):
    """Accept only compatible parents and charge for projection at both seams."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (not 1 <= len(pictures) <= 9 or len(pictures) != len(errors)
            or any(not np.isfinite(e) or e < 0. for e in errors)
            or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                   or not camera.contains(raw, p) for p in pictures)):
        raise ValueError("Expected one to nine predictions from one observation")
    limit = 2.*errors[0]**2
    eligible = [i for i, e in enumerate(errors) if e**2 <= limit]
    if len(eligible) == 1:
        return
    for recipe in recipes(regions.distances([pictures[i] for i in eligible])):
        indices = tuple(eligible[i] for i in recipe)
        mix = assemble(pictures, indices)
        gap = np.float32(camera.forward(mix))-raw
        error = float(np.hypot(max(errors[i] for i in indices), np.mean(gap**2)**.5))
        if error**2 <= limit:
            yield camera.project_smooth(raw, mix) if gap.any() else mix, error, indices

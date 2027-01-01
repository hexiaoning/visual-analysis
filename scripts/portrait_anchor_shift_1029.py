"""Fit paired local displacements, removing camera translation before rendering."""
from itertools import product

import cv2
import numpy as np

from portrait_echo_1008 import band
from portrait_curve_replay_1027 import choose

CENTERS = ((192, 236), (320, 236), (256, 312), (256, 374))


def endpoints(raw, prior):
    """Compare all equal-exposure pairs on a 4px lattice via their Gram matrix."""
    if raw.shape != (128, 128) or prior.shape != raw.shape or not np.isfinite([raw, prior]).all():
        raise ValueError("Expected two finite 128px bands")
    shifts = np.array(list(product(range(-5, 6), repeat=2)), dtype='f')
    length = (shifts**2).sum(1)
    cost = .0006*(length[:, None]+length)
    results = []
    for x, y in CENTERS:
        x, y = x//4, y//4
        patch = raw[y-10:y+10, x-14:x+14].ravel()
        window = prior[y-15:y+15, x-19:x+19]
        bank = np.lib.stride_tricks.sliding_window_view(window, (20, 28)).reshape(121, -1)
        gram = bank@bank.T
        diag = gram.diagonal()
        dot = bank@patch
        norm = np.sqrt(np.maximum(diag[:, None]+diag+2*gram, 0)*(patch@patch)+1.)
        score = (dot[:, None]+dot)/norm-cost
        i, j = np.unravel_index(score.argmax(), score.shape)
        results.append(shifts[[i, j], ::-1]*4.)
    return np.array(results)


def relative(pairs):
    """Resolve endpoint order across parts, then cancel rigid displacement."""
    if pairs.shape != (4, 2, 2) or not np.isfinite(pairs).all():
        raise ValueError("Expected four pairs of XY offsets")
    delta = (pairs[:, 1]-pairs[:, 0])*.5
    signs = np.array([(1, *p) for p in product((-1, 1), repeat=3)], dtype='f')
    best = np.argmax(((signs@delta)**2).sum(1))
    motion = signs[best, :, None]*delta
    center = pairs.mean(1)
    return center-center.mean(0), motion-motion.mean(0)


def render(pic, shifts):
    if not np.any(shifts):
        return pic.copy()
    y, x = np.indices((128, 128), dtype='f')*4+1.5
    field = np.zeros((128, 128, 2), 'f')
    total = np.full_like(x, .08)
    for (cx, cy), move in zip(CENTERS, shifts, strict=True):
        weight = np.exp(-((x-cx)**2+(y-cy)**2)/(2*37.**2))
        total += weight
        field += weight[..., None]*move
    field = cv2.resize(field/total[..., None], (512, 512))
    slope = np.hypot(*[np.linalg.norm(np.diff(field, axis=k), axis=2).max() for k in (0, 1)])
    field *= min(1., .65/max(.001, slope))
    y, x = np.indices((512, 512), dtype='f')
    return cv2.remap(pic, np.stack((x, y), -1)+field, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def infer(raw, prior_fn, detect):
    prior = prior_fn(raw)
    pairs = endpoints(band(raw), band(prior))
    center, motion = relative(pairs)
    pics = [prior, *[render(prior, center+t*motion) for t in (0, -1, 1)]]
    result = choose(raw, pics, detect)
    result['pairs'] = pairs.tolist()
    return pics, result
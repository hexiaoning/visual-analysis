"""Combine multiscale boundary predictions without mixing inconsistent branches."""
from itertools import permutations

import cv2
import numpy as np

from portrait_branches import measured_features
from portrait_contour_969 import screen_route
from portrait_guided_phase import edge_strength
from portrait_patch_972 import select
from portrait_polyphase_976 import phase_average
from portrait_retain_anchor import distinct_views


def pairing(coarse, fine):
    """Choose one assignment across the whole face; keep the common output fixed."""
    def unit(x):
        if x.shape != (5, 512, 512) or not np.isfinite(x).all():
            raise ValueError("Expected five finite full-size corrections")
        v = (x[1:]-x[:1])[:, 176:420:2, 120:392:2].reshape(4, -1)
        return v/np.maximum(1.e-6, np.linalg.norm(v, axis=1, keepdims=True))
    scores = unit(coarse)@unit(fine).T
    order = max(permutations(range(4)), key=lambda p: scores[np.arange(4), p].sum())
    return [0, *[i+1 for i in order]]


def fuse(coarse, fine):
    order = pairing(coarse, fine)
    result = []
    for wide, j in zip(coarse, order):
        smooth = cv2.GaussianBlur(fine[j], (0, 0), 1.5)
        result.append(wide+fine[j]-smooth)
    return np.stack(result), order


def corrections(gray, net):
    features = (gray-cv2.blur(gray, (15, 15)))/16.
    return 48.*np.tanh(phase_average(net, features[None, None]))


def generate(source, models):
    if source.shape != (512, 512, 3) or source.dtype != np.uint8:
        raise ValueError("Expected an aligned BGR observation")
    gray = np.rint(source.astype('f')@np.float32([.114, .587, .299]))
    small = corrections(cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA), models[0])
    coarse = np.stack([cv2.resize(x, (512, 512), interpolation=cv2.INTER_CUBIC) for x in small])
    fine = corrections(gray, models[1])
    combined, order = fuse(coarse, fine)

    def render(x):
        return np.rint(source.astype('f')+x[..., None]).clip(0, 255).astype('uint8')
    return render(combined), render(fine), order


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    combined, fine, order = generate(clean, models)
    pics = np.stack([source, *combined])
    features = measured_features(pics, np.ones((512, 512), 'f'))
    fit = features@features[0]
    sharp = [float(edge_strength(p)) for p in pics]
    row = dict(edge=sharp, fit=fit.tolist(), screen=screen, energy=energy, order=order,
               rms=float(np.sqrt(np.mean((combined[0].astype('f')-source)**2))))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, fine, row
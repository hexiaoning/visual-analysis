"""Detect near duplicates by comparing local contrast before and after dense alignment."""
import cv2
import numpy as np

from portrait_local_teacher_1020 import gray
from portrait_scale_residual import REGIONS


def contrast(image):
    y = gray(image).astype('f')[128:448, 80:432]
    return cv2.GaussianBlur(y, (0, 0), 1.5)-cv2.GaussianBlur(y, (0, 0), 8.)


def residual(a, b):
    def prep(x):
        return np.clip(128.+x*2., 0., 255.).astype('uint8')
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    delta = dis.calc(prep(a), prep(b), None)
    delta *= np.minimum(1., 20./np.maximum(np.linalg.norm(delta, axis=2), .01))[..., None]
    y, x = np.indices(a.shape, dtype='f')
    aligned = cv2.remap(b, np.stack((x, y), -1)+delta, None, cv2.INTER_LINEAR)
    result = []
    for u, v in REGIONS:
        region = np.s_[v-128-34:v-128+35, u-80-50:u-80+51]
        before, after = [np.sqrt(np.mean((a[region]-p[region])**2)) for p in (b, aligned)]
        result.append(min(before, after)/max(2., .35*before))
    return np.asarray(result)


def novelty(first, second):
    a, b = contrast(first), contrast(second)
    return np.minimum(residual(a, b), residual(b, a))


# Fifth percentile of 33 real training pairs that passed the earlier two-way test.
MIN_RESIDUAL = .36245380640029906


def distinct(first, second):
    """A veto only. Positive scores do not establish different appearances."""
    return bool(np.count_nonzero(novelty(first, second) >= MIN_RESIDUAL) >= 2)


def prune(images, ids):
    """Use after the existing appearance tests. Never add candidates."""
    kept = []
    for j in ids:
        if not 0 <= j < len(images):
            raise ValueError('Unknown candidate')
        if all(distinct(images[i], images[j]) for i in kept):
            kept.append(j)
    return kept
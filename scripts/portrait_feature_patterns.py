"""Compare visible eye and mouth contours, allowing independent alignment jitter."""
from functools import lru_cache
import cv2
import numpy as np


def patches(pic):
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    areas = ((193, 240, 40, 23), (319, 240, 40, 23), (256, 368, 56, 30))
    out = []
    for lo, hi in ((1.8, 6.), (3.2, 12.)):
        detail = cv2.GaussianBlur(y, (0, 0), lo)-cv2.GaussianBlur(y, (0, 0), hi)
        out.append([detail[cy-h-10:cy+h+10, cx-w-10:cx+w+10] for cx, cy, w, h in areas])
    return out


def gaps(a, b):
    def gap(x, y):
        pattern = x[10:-10, 10:-10]
        if min(pattern.std(), y.std()) < 2.:
            return 0.
        return 1.-float(cv2.matchTemplate(y, pattern, cv2.TM_CCOEFF_NORMED).max())

    return np.array([[min(gap(x, y), gap(y, x)) for x, y in zip(left, right)]
                     for left, right in zip(a, b)])


def distinct(scores):
    # Repeated changes of shape may include disocclusions (e.g. teeth).
    # An isolated mismatch at one eye is not enough.
    fine, broad = scores
    return np.count_nonzero((fine >= .22) & (broad >= .065)) >= 2


def supplement(pictures, different):
    """For final registered photos, test the regions even when tracks fail."""
    @lru_cache(maxsize=None)
    def local(i):
        return patches(pictures[i])

    def compare(i, j):
        return different(i, j) or distinct(gaps(local(i), local(j)))
    return compare

"""Reject pairs whose low-frequency facial edge layout is almost unchanged."""
import cv2
import numpy as np

from portrait_scale_residual import REGIONS


def layout(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError('expected aligned BGR8 image')
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    patches = []
    for u, v in REGIONS:
        patch = y[v-48:v+48, u-64:u+64]
        scales = []
        for sigma in (6., 12.):
            a = cv2.GaussianBlur(patch, (0, 0), sigma)
            dx = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125)
            dy = cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125)
            # Preserve polarity. Opposite edges should not average to zero.
            z = np.stack([dx, dy, -dx, -dy], axis=-1).clip(min=0.)
            cells = cv2.resize(z, (16, 12), interpolation=cv2.INTER_AREA)
            scales.append(cells[2:-2, 2:-2])
        patches.append(scales)
    return np.asarray(patches)


def distance(a, b):
    if a.shape != (4, 2, 8, 12, 4) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError('invalid layout')
    # A contrast change alone should cost little. Regularize flat regions.
    def normalize(x):
        return x / np.sqrt(np.sum(x*x, axis=(2, 3, 4), keepdims=True) + 4.)
    error = normalize(a) - normalize(b)
    both = np.sqrt(np.sum(error*error, axis=(2, 3, 4))).min(axis=1)
    return float(np.sort(both)[-2])


def threshold(controls):
    """Calibrate on all known duplicates."""
    a = np.asarray(controls, dtype=float)
    if a.ndim != 1 or len(a) < 10 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('expected at least ten valid control distances')
    return float(np.quantile(a, .95, method='higher'))


def filter_links(images, links, cutoff):
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('invalid cutoff')
    cache = {}
    kept = []
    for i, j in links:
        if not 0 <= i < j < len(images):
            raise ValueError('expected increasing valid indices')
        for k in (i, j):
            if k not in cache:
                cache[k] = layout(images[k])
        if distance(cache[i], cache[j]) > cutoff:
            kept.append((i, j))
    return kept
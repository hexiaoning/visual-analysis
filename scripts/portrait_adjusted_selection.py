"""Compare exposure-mode proposals using only the observed crop at inference."""
import numpy as np

from portrait_branches import measured_features
from portrait_retain_anchor import distinct_views


def select_adjusted(pictures, support, *, minimum=.75):
    """Keep the best supported adjusted mode, then test complementary views.

    Layout: network center, four calibrated modes, optional alternatives, input.
    """
    if len(pictures) < 6 or not 0. <= minimum <= 1.:
        raise ValueError("Need a center, four calibrated modes, input and valid threshold")
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in pictures):
        raise ValueError("Expected aligned BGR byte images")
    try:
        features = measured_features(pictures, support)
    except ValueError as error:
        if "Missing observed facial region" not in str(error):
            raise
        return [], np.zeros(len(pictures))
    fit = np.clip(features@features[-1], 0., 1.)
    order = sorted(range(len(pictures)-1),
                   key=lambda i: (not 1 <= i <= 4, -fit[i]))
    different = distinct_views(pictures, pictures[-1])
    kept = []
    for i in order:
        if fit[i] >= minimum and all(different(i, k) for k in kept):
            kept.append(i)
            if len(kept) == 2:
                break
    return kept, fit


def local_extremes(adjusted):
    """Extend the dominant signed pattern in each region, with smooth transitions."""
    import cv2
    if adjusted.shape != (4, 512, 512) or not np.isfinite(adjusted).all():
        raise ValueError("Expected four finite luminance maps")
    center = adjusted.mean(0)
    delta = adjusted-center
    low = np.stack([cv2.GaussianBlur(x, (0, 0), 1.35) for x in delta])
    yy, xx = np.indices(center.shape, dtype='f')
    total = np.zeros_like(center)
    variation = np.zeros_like(center)
    for x, y, sx, sy in ((192, 236, 55, 35), (320, 236, 55, 35),
                         (256, 307, 44, 39), (256, 374, 68, 36)):
        mask = np.exp(-.5*(((xx-x)/sx)**2+((yy-y)/sy)**2))
        local = low[:, ::4, ::4].reshape(4, -1)
        weighted = local*mask[::4, ::4].ravel()
        _, v = np.linalg.eigh(weighted@local.T)
        axis = v[:, -1]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        change = (axis@low.reshape(4, -1)).reshape(center.shape)
        # Bound extrapolation where predicted differences could saturate.
        variation += mask*(38.*np.tanh(change*(2.4/38.)))
        total += mask
    variation /= np.maximum(total, .30)
    return np.stack([center-variation, center+variation])

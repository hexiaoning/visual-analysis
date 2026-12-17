"""Inverse for an equal, two-frame exposure in 8-bit code space (research only).

Only the blended crop enters propose(). This is a controlled camera model,
not a test for whether a real capture is a double exposure.
"""
import cv2
import numpy as np

from portrait_screen_hypotheses import _check
from portrait_shutter_detail import different


def expose(first, second):
    """Round the mean upward at a tie, independently for each channel."""
    _check(first)
    _check(second)
    return ((first.astype(np.uint16) + second + 1) // 2).astype(np.uint8)


def _offset(raw):
    # Find repeated facial contours. Normalize local energy before correlating
    # so one strong edge outside the eyes cannot dominate by contrast alone.
    src = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def smooth(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    band = smooth(src, 1.2) - smooth(src, 4.)
    band /= np.sqrt(1. + smooth(band * band, 8.))
    face = band[186:394, 150:362]
    area = band[122:458, 86:426]
    response = cv2.matchTemplate(area, face, cv2.TM_CCOEFF_NORMED)
    response = .5 * (response + response[::-1, ::-1])
    peak = response - smooth(response, 4.)
    yy, xx = np.mgrid[-64:65, -64:65]
    peak[np.hypot(yy, xx) < 10] = -2.
    _, value, _, (u, v) = cv2.minMaxLoc(peak)
    return u - 64, v - 64, value


def _split(raw, dx, dy):
    image = raw.astype(np.float32)
    detail = cv2.GaussianBlur(image, (0, 0), .75) - cv2.GaussianBlur(image, (0, 0), 10.)

    def mean(x):
        return cv2.GaussianBlur(x.mean(2), (0, 0), 4.)

    def support(x, y):
        matrix = np.float32([[1, 0, x], [0, 1, y]])
        shifted = cv2.warpAffine(detail, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        similarity = 2 * mean(detail * shifted) / (1. + mean(detail * detail + shifted * shifted))
        return np.maximum(0., similarity)

    # The direction sign only exchanges the two members. Limit both changes
    # with the same headroom to avoid clipping away the observed average.
    weight = np.tanh(2.8 * (support(dx, dy) - support(-dx, -dy)))
    z = raw.astype(np.int16)
    radius = np.minimum(z, 255 - z)
    step = np.clip(np.rint(weight[:, :, None] * detail), -radius, radius).astype(np.int16)
    return (z + step).astype(np.uint8), (z - step).astype(np.uint8)


def propose(raw):
    """Return an unordered pair or abstain. Peak strength is not a probability."""
    _check(raw)
    dx, dy, strength = _offset(raw)
    if strength < .10:
        return ()
    first, second = _split(raw, dx, dy)
    if not different(first, second) or not different(second, first):
        return ()
    return first, second

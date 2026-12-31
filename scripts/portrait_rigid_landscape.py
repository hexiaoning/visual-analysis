"""Measure sensitivity to rigid displacement without warping individual features."""
import cv2
import numpy as np

REGIONS = ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160))


def gradient(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected 512px BGR8")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.GaussianBlur(y, (15, 15), 1.6)
    return np.stack([cv2.Sobel(y, -1, j, 1-j) for j in (0, 1)], 2)


def landscape(reference, candidate, support, radius=24):
    """Return four-region gradient cosine for integer translations, y then x.

    At offset (dy, dx), compare reference[y,x] with candidate[y+dy,x+dx].
    Support is in reference coordinates, identical for all tested translations.
    """
    if (type(radius) is not int or not 0 <= radius <= 48 or support.shape != (512, 512)
            or not np.isfinite(support).all()):
        raise ValueError("Invalid radius or support")
    good = cv2.erode((support == 1).astype(np.uint8), np.ones((17, 17), np.uint8))
    a, b = gradient(reference), gradient(candidate)
    energy = np.sum(b*b, 2)
    score = np.zeros((2*radius+1,)*2, dtype='f')
    for x, y, w in REGIONS:
        mask = good[y:y+88, x:x+w].astype('f')
        if not mask.any():
            raise ValueError("Missing measured region")
        target = a[y:y+88, x:x+w]*mask[..., None]
        window = np.s_[y-radius:y+88+radius, x-radius:x+w+radius]
        dot = cv2.matchTemplate(b[window], target, cv2.TM_CCORR)
        power = cv2.matchTemplate(energy[window], mask, cv2.TM_CCORR)
        denom = np.linalg.norm(target)*np.sqrt(np.maximum(power, 0.))
        score += .25*np.clip(np.divide(dot, denom, out=np.zeros_like(dot),
                                      where=denom > 1.e-6), -1., 1.)
    return score


def offset(scores):
    """Resolve ties by preferring the smallest displacement."""
    n = len(scores)
    if not n % 2 or scores.shape != (n, n) or not np.isfinite(scores).all():
        raise ValueError("Expected an odd square score map")
    shifts = np.argwhere(scores == scores.max())-n//2
    dy, dx = shifts[np.argmin(np.sum(shifts**2, axis=1))]
    return int(dx), int(dy)


def shift(pic, xy):
    dx, dy = xy
    return cv2.warpAffine(pic, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                          (512, 512), borderMode=cv2.BORDER_REPLICATE)
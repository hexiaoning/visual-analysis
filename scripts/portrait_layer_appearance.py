"""Compare appearance after compensating for the measured resampling grids."""
import cv2
import numpy as np


def _canonical(pic, grid):
    # Inverse sampling coordinates encode the rotation that undoes the warp.
    angle = np.degrees(np.arctan2(grid[1], grid[0]))
    matrix = cv2.getRotationMatrix2D((255.5, 255.5), angle, 1.)
    y = pic.astype(np.float32).mean(2)
    y = cv2.GaussianBlur(y, (0, 0), 1.3)-cv2.GaussianBlur(y, (0, 0), 5.)
    y /= np.sqrt(cv2.GaussianBlur(y*y, (0, 0), 8.)+2.)
    return cv2.warpAffine(y, matrix, (512, 512), flags=cv2.INTER_CUBIC)


def _similarity(x, y):
    denominator = max(1.e-6, np.sqrt(np.mean(x*x)*np.mean(y*y)))
    return float(np.mean(x*y)/denominator)


def _crop(x):
    return x[76:-76, 76:-76]


def representatives(pair, grids):
    """Return output indices and diagnostics. A weak match never merges layers."""
    a, b = map(_canonical, pair, grids)
    window = cv2.createHanningWindow((360, 360), cv2.CV_32F)
    # phaseCorrelate may multiply its arguments by the window in place.
    shift, response = cv2.phaseCorrelate(_crop(a).copy(), _crop(b).copy(), window)
    dx, dy = shift
    stats = dict(translation=[dx, dy], response=response)
    if response < .4 or np.hypot(dx, dy) > 12.:
        return (0, 1), stats

    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(b, matrix, (512, 512), flags=cv2.INTER_CUBIC)
    overall = _similarity(_crop(a), _crop(aligned))
    regions = {}
    for name, x, y, w, h in (
        ('left', 193, 240, 47, 32), ('right', 319, 240, 47, 32),
        ('nose', 256, 309, 44, 33), ('mouth', 256, 373, 66, 32),
    ):
        roi = np.s_[y-h:y+h, x-w:x+w]
        regions[name] = _similarity(a[roi], aligned[roi])
    stats.update(overall=overall, regions=regions)
    if overall < .75 or min(regions.values()) < .82 or np.mean(list(regions.values())) < .90:
        return (0, 1), stats

    # Keep one of the unwarped estimates. The denser lattice has more scene
    # samples for the same field of view. Do not blur it by averaging again.
    index = max((0, 1), key=lambda i: np.hypot(*grids[i][:2]))
    return (index,), stats

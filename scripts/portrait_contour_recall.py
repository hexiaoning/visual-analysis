"""Offline evaluation of regional portrait edges on aligned 512-pixel images.

Only the evaluator receives the sharp reference. The generator never sees it.
Distances and filter scales are in aligned pixels. Scores describe local edge
support, not identity, perceptual equality or a calibrated probability.
"""
import cv2
import numpy as np

from portrait_screen_alternatives import REGIONS
from portrait_screen_hypotheses import _check


def _gradients(gray, sigma):
    x = cv2.GaussianBlur(gray, (0, 0), sigma)
    dx = cv2.Sobel(x, -1, 1, 0, scale=.125)
    dy = cv2.Sobel(x, -1, 0, 1, scale=.125)
    return dx, dy, cv2.magnitude(dx, dy)


def describe(image):
    """Select strong local maxima across edge normals, independently per region."""
    _check(image)
    y = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)
    dx, dy, mag = _gradients(y, 1.1)
    _, _, broad = _gradients(y, 3.4)
    # Broad gradients can cancel at a narrow dark line. A small floor avoids
    # treating one grey-level changes near such a cancellation as high detail.
    strength = mag / (broad + .5)
    fields = np.stack([dx, dy, mag, strength], axis=-1)
    peaks = np.zeros_like(mag, dtype=bool)
    samples = {}
    for name, (x, y, w, h) in REGIONS.items():
        j, i = np.mgrid[y-h-8:y+h+8, x-w-8:x+w+8]
        m = mag[j, i]
        u = np.rint(dx[j, i] / np.maximum(m, .001)).astype(int)
        v = np.rint(dy[j, i] / np.maximum(m, .001)).astype(int)
        maxima = (m > mag[j-v, i-u]) & (m >= mag[j+v, i+u]) & (m >= 2.)
        peaks[j[maxima], i[maxima]] = True
        maxima &= (i >= x-w) & (i < x+w) & (j >= y-h) & (j < y+h)
        rows, cols = j[maxima], i[maxima]
        # One per 4x4 cell keeps a single contour from dominating the count.
        order = np.argsort(-mag[rows, cols], kind='stable')
        cells = rows[order] // 4 * 128 + cols[order] // 4
        first = np.unique(cells, return_index=True)[1]
        choose = order[np.sort(first)[:80]]
        samples[name] = (rows[choose], cols[choose])
    return fields, samples, peaks


def support(source, target, radius=3):
    """Fraction of source edge samples supported by the target within a disk."""
    if not isinstance(radius, int) or not 0 <= radius <= 8:
        raise ValueError('Invalid radius')
    fields, samples, _ = source
    offsets = np.arange(-radius, radius+1)
    oy, ox = np.meshgrid(offsets, offsets)
    disk = ox*ox + oy*oy <= radius*radius
    scores = {}
    for name, (rows, cols) in samples.items():
        if not rows.size:
            scores[name] = (0, 0)
            continue
        a = fields[rows, cols, :][:, None, :]
        iy, ix = rows[:, None]+oy[disk], cols[:, None]+ox[disk]
        b = target[0][iy, ix]
        peaks = target[2][iy, ix]
        cosine = (a[..., 0]*b[..., 0] + a[..., 1]*b[..., 1])
        aligned = cosine >= .8660254*a[..., 2]*b[..., 2]
        similar = ((b[..., 2] >= .6*a[..., 2]) & (.6*b[..., 2] <= a[..., 2]) &
                   (b[..., 3] >= .8*a[..., 3]) & (.8*b[..., 3] <= a[..., 3]))
        scores[name] = (int((aligned & similar & peaks).any(axis=1).sum()), int(rows.size))
    return scores


def compare(reference, candidate, radius=3):
    """Return both directions. Regions with no strong samples are unscored."""
    def average(result):
        valid = [hits / total for hits, total in result.values() if total]
        return float(np.mean(valid)) if valid else None

    forward = support(reference, candidate, radius)
    reverse = support(candidate, reference, radius)
    return dict(recall=average(forward), precision=average(reverse),
                reference=forward, candidate=reverse)

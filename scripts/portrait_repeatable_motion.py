"""Test whether multiple facial regions exhibit repeatable changes in shape."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from portrait_screen_alternatives import REGIONS, band, distance
import portrait_opening as opening


def _tracking_points():
    clouds = []
    for x, y, w, h in REGIONS.values():
        yy, xx = np.mgrid[-h:h+1:5, -w:w+1:5]
        inside = (xx/w)**2+(yy/h)**2 <= .78
        clouds.append(np.column_stack((x+xx[inside], y+yy[inside])))
    return np.concatenate(clouds).astype(np.float32), np.cumsum([len(c) for c in clouds])[:-1]


def _texture(pic):
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = gray-cv2.GaussianBlur(gray, (0, 0), 9.)
    energy = cv2.GaussianBlur(contrast**2, (0, 0), 9.)
    return np.clip(128.+48.*contrast/np.sqrt(energy+36.), 0., 255.).astype(np.uint8)


def _motion(left, right, points, scale):
    def view(img):
        if scale == 1.:
            return img
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    opts = dict(winSize=(17, 17), maxLevel=1, minEigThreshold=.001)
    a, b = view(left), view(right)
    x = (points+.5)*scale-.5
    y, good, _ = cv2.calcOpticalFlowPyrLK(a, b, x, None, **opts)
    z, back, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None, **opts)
    valid = (good[:, 0] != 0) & (back[:, 0] != 0) & (np.linalg.norm(z-x, axis=1) < .9)
    return (y-x)/scale, valid


def _remove_pose(points, motion, valid):
    # Fit a common scale and rotation, robust to individual moving features.
    # Use floating point coordinates centered on the valid points.
    if np.count_nonzero(valid) < 6:
        return motion
    motion = np.where(valid[:, None], motion, 0.)
    x = points.astype(np.float64)
    w = valid.astype(np.float64)
    for _ in range(3):
        centered = x-np.average(x, axis=0, weights=w)
        rotation = centered[:, ::-1]*[-1., 1.]
        delta = motion-np.average(motion, axis=0, weights=w)
        power = max(1., np.sum(w[:, None]*centered**2))
        stretch = np.sum(w[:, None]*centered*delta)/power
        spin = np.sum(w[:, None]*rotation*delta)/power
        residual = delta-stretch*centered-spin*rotation
        w = valid/np.maximum(1., np.linalg.norm(residual, axis=1))
    return residual


def displacement(left, right):
    """75th percentile non-rigid movement in pixels at both resolutions."""
    points, cuts = _tracking_points()
    a, va = _motion(left, right, points, 1.)
    b, vb = _motion(left, right, points, .75)
    valid = va & vb & (np.linalg.norm(a-b, axis=1) < 1.)
    a = _remove_pose(points, a, valid)
    b = _remove_pose(points, b, valid)
    scores = []
    for group in np.split(np.arange(len(points)), cuts):
        keep = group[valid[group]]
        if 2*len(keep) < len(group):
            scores.append(0.)
            continue
        motion = []
        for field in (a[keep], b[keep]):
            centered = field-np.median(field, axis=0)
            motion.append(np.linalg.norm(centered, axis=1))
        scores.append(float(np.percentile(np.minimum(*motion), 75.)))
    return np.asarray(scores)


def stable(movement, fine):
    """Two areas must each have a structural and a texture change."""
    texture = np.asarray([fine[k] for k in REGIONS])
    useful = (np.asarray(movement) >= 1.1) & (texture >= .075)
    return bool(np.count_nonzero(useful) >= 2 and
                (max(np.asarray(movement)[useful]) >= 1.6 or max(texture[useful]) >= .14))


def signatures(images, landmarks=None):
    """Build a pair test with caches confined to the current observation."""
    @lru_cache(maxsize=None)
    def high(i):
        return band(images[i], (1.4, 7.))

    @lru_cache(maxsize=None)
    def texture(i):
        return _texture(images[i])

    @lru_cache(maxsize=None)
    def heights(i):
        return opening.measure(images[i], landmarks)

    def different(i, j):
        a, b = high(i), high(j)
        fine = distance(a, b)
        if sum(v >= .075 for v in fine.values()) >= 2:
            u, v = texture(i), texture(j)
            movement = np.minimum(displacement(u, v), displacement(v, u))
            if stable(movement, fine):
                return True
        # Ambiguous or occluded features may not admit reliable point tracks.
        if landmarks is None or max(min(fine['left'], fine['right']), fine['mouth']) < .15:
            return False
        return opening.change(heights(i), heights(j), fine) is not None
    return different


def extend(fixed, options, different, errors):
    """Prioritize fixed views, and maximize mutually distinct additions."""
    eligible = [i for i in options if all(different(i, j) for j in fixed)]
    pairs = {(a, b): different(a, b) for a, b in combinations(eligible, 2)}
    for size in range(len(eligible), 0, -1):
        choices = [group for group in combinations(eligible, size)
                   if all(pairs[pair] for pair in combinations(group, 2))]
        if choices:
            return min(choices, key=lambda group: sum(errors[i] for i in group))
    return ()


def select(pics, errors, landmarks=None):
    if (not 1 <= len(pics) <= 6 or len(pics) != len(errors)
            or not all(np.isfinite(v) and v >= 0 for v in errors)):
        raise ValueError("Expected up to six proposals and finite replay errors")
    eligible = [i for i in range(1, len(pics)) if errors[i]**2 <= 2.*errors[0]**2]
    return (0, *extend((0,), eligible, signatures(pics, landmarks), errors))

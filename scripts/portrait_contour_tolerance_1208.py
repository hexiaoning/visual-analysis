"""Reference-side portrait diagnostics with bounded, bidirectional contour matching."""
import cv2
import numpy as np


REGIONS = ((193, 233), (319, 233), (256, 307), (256, 370))


def contours(image, *, shape=False):
    """Extract signed gradients and fine detail, retaining local contrast."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError('expected one aligned BGR8 portrait')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    result = []
    for x, y in REGIONS:
        crop = gray[y-44:y+44, x-60:x+60]
        low = cv2.GaussianBlur(crop, (0, 0), 2.5 if shape else 1.25)
        dx, dy = [cv2.Sobel(low, -1, i, 1-i, scale=.125) for i in (1, 0)]
        fine = np.zeros_like(crop) if shape else crop-low
        norm = cv2.boxFilter(dx*dx+dy*dy+fine*fine, -1, (19, 19))
        result.append(np.stack((dx, dy, fine), -1) / np.sqrt(norm+9.)[..., None])
    return np.stack(result)


def _direction(left, right):
    """Each 20px tile can shift at most two pixels on either axis, without warping."""
    scores = []
    for a, b in zip(left, right):
        costs = []
        for y in range(4, 65, 15):
            for x in range(4, 97, 15):
                target = a[y:y+20, x:x+20]
                search = b[y-2:y+22, x-2:x+22]
                cross = cv2.matchTemplate(search, target, cv2.TM_CCORR)
                power = cv2.integral(np.sum(search**2, axis=-1))
                energy = power[20:, 20:]-power[20:, :-20]-power[:-20, 20:]+power[:-20, :-20]
                total = energy+(target*target).sum()
                costs.append(np.maximum(0., total-2*cross).min() / (total.mean()+36.))
        scores.append(.5*np.mean(costs)+.5*np.quantile(costs, .8))
    return np.array(scores)


def distance(left, right):
    if (left.shape != (4, 88, 120, 3) or left.shape != right.shape
            or left.dtype != np.float32 or right.dtype != np.float32
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError('expected two contour maps')
    return np.maximum(_direction(left, right), _direction(right, left))


def cutoff(positive, negative):
    """Minimize the larger class error, breaking ties against false matches."""
    a, b = [np.asarray(v, dtype=float) for v in (positive, negative)]
    if any(v.ndim != 1 or not len(v) or not np.isfinite(v).all() or np.any(v < 0)
           for v in (a, b)):
        raise ValueError('invalid calibration examples')
    def loss(t):
        miss = np.mean(a > t)
        extra = np.mean(b <= t)
        return max(miss, extra), extra, miss
    return float(min(np.unique(np.r_[0., a, b]), key=loss))


def propose(obs, proposals, quality, vectors, threshold, *, shape_threshold, prefer_clear=True):
    """Pick a central face and at most one alternative differing in multiple regions."""
    from portrait_feature_fidelity_1051 import camera_for
    cam = camera_for(obs)
    n = len(proposals)
    if (not n or not 0 < threshold < 1 or not 0 < shape_threshold < 1 or np.shape(quality) != (n,)
            or not np.isfinite(quality).all() or vectors.ndim != 2 or len(vectors) != n
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1.e-4)
            or not all(cam.contains(obs, x) for x in proposals)):
        raise ValueError('invalid pool or calibration')
    good = [j for j in range(n) if quality[j] > 0 and vectors[j] @ vectors[0] >= .78]
    if len(good) < 2:
        return good
    codes = {j: contours(proposals[j]) for j in good}
    costs = {}
    for i in good:
        for j in good:
            if j > i:
                costs[i, j] = costs[j, i] = distance(codes[i], codes[j])
    center = min(good, key=lambda i: (sum(costs[i, j].max() for j in good if j != i), -quality[i]))
    def separation(j):
        # Two of the left eye, right eye and mouth must disagree.
        return np.median(costs[center, j][[0, 1, 3]])
    others = [j for j in good if j != center and separation(j) > threshold
              and vectors[j] @ vectors[center] >= .78]
    if others:
        anchor = contours(proposals[center], shape=True)
        def geometry(j):
            shape = distance(anchor, contours(proposals[j], shape=True))
            return np.median(shape[[0, 1, 3]])
        other = max(others, key=geometry)
        if geometry(other) > shape_threshold:
            return [center, other]
    # Once the variants collapse to one displayed appearance, keep its sharpest
    # member only when it still agrees with the central proposal.
    if prefer_clear:
        stable = [j for j in good if vectors[j] @ vectors[center] >= .78]
        return [max(stable, key=lambda j: quality[j])]
    return [center]
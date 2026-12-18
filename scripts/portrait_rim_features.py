"""Bilateral rim and bridge descriptors for aligned block observations and candidates."""
import cv2
import numpy as np


def features(image):
    if (image.dtype != np.uint8 or image.shape not in ((32, 32, 3), (512, 512, 3))):
        raise ValueError('Expected an aligned BGR8 image')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    k = len(gray)//32
    # Preserve the very different bandwidths of source and restored portrait.
    z = gray[10*k:20*k, 6*k:26*k]
    parts = []
    for size in ((20,) if k == 1 else (40, 100)):
        a = cv2.resize(z, (size, size//2), interpolation=cv2.INTER_AREA)
        center = cv2.GaussianBlur(a, (0, 0), 1.4)
        hp = a-center
        strength = np.sqrt(cv2.GaussianBlur(hp**2, (0, 0), 2.5)+12.**2)
        b = hp/strength
        gx, gy = [cv2.Sobel(b, cv2.CV_32F, dx, 1-dx, scale=.25) for dx in (1, 0)]
        # Reflection exchanges the two diagonal orientations. Pool them
        # before comparing hemispheres so either temple can carry a glint.
        a45, a135 = abs(gx+gy), abs(gx-gy)
        directions = [b, abs(gx), abs(gy), np.minimum(a45, a135), np.maximum(a45, a135)]
        for channel in directions:
            sym = (channel+channel[:, ::-1])*.5
            both = np.minimum(channel, channel[:, ::-1])
            for part in (sym, both):
                pool = cv2.resize(part[:, :size//2], (10, 10), interpolation=cv2.INTER_AREA)
                parts.append(pool.ravel())
    return np.concatenate(parts).astype(float)


def fit(x, marks):
    # All views of a single photo stay in the same fold.
    x = np.asarray(x, float)
    y = np.asarray(marks, float)
    if (x.ndim != 2 or x.shape[1] not in (1000, 2000) or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()
            or min(y.sum(), len(y)-y.sum()) < 4):
        raise ValueError('Need separate positive and negative examples')
    # Fisher discriminant with diagonal loading and a low-rank solve.
    pos, neg = x[y == 1].mean(0), x[y == 0].mean(0)
    z = x-np.where(y[:, None] == 1, pos, neg)
    gram = z@z.T
    delta = pos-neg
    ridge = max(.001, .8*np.trace(gram)/len(x))
    direction = delta-z.T@np.linalg.solve(gram+ridge*np.eye(len(x)), z@delta)
    gap = direction@delta
    if gap <= 1.e-6:
        raise ValueError('Degenerate features')
    w = direction/gap
    return dict(weights=w.tolist(), offset=float(neg@w))


def score(image, model):
    x = features(image)
    w = np.asarray(model['weights'], float)
    bias = float(model['offset'])
    if w.shape != x.shape or not np.isfinite(w).all() or not np.isfinite(bias):
        raise ValueError('Wrong feature head')
    return float(x@w-bias)

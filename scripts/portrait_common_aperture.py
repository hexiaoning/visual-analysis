"""Small nonnegative camera corrections shared by two predicted exposures."""
import cv2
import numpy as np

from portrait_grid_exposure import UNITS, _weights


def _redistribute(tables):
    """Euclidean simplex projection, with one independently normalized row per corner."""
    flat = tables.reshape(len(tables), -1)
    ordered = np.sort(flat, axis=1)[:, ::-1]
    cuts = (np.cumsum(ordered, axis=1)-1.)/np.arange(1, flat.shape[1]+1)
    return np.maximum(flat-cuts.max(axis=1, keepdims=True), 0.).reshape(tables.shape)


def _quantize(tables):
    values = tables.reshape(len(tables), -1)*UNITS
    counts = np.floor(values).astype(np.int64)
    for row, target in zip(counts, values, strict=True):
        leftover = UNITS-int(row.sum())
        row[np.argsort(row-target, kind='stable')[:leftover]] += 1
    return counts.reshape(tables.shape)


def fit_common(raw, pair, counts, *, movable=.25, steps=48):
    """Estimate a shared nonnegative blur close to a fitted motion kernel.

    Enforce a lower bound on every original tap. Work only on the two
    predictions and the recorded bitmap, then replay rounded outputs separately.
    """
    k = np.asarray(counts)
    if (raw.ndim != 3 or raw.dtype != np.uint8 or raw.shape[2] != 3 or min(raw.shape[:2]) < 2
            or pair.shape != (2, *raw.shape) or pair.dtype != np.uint8
            or k.ndim != 3 or k.shape[0] != 4 or k.dtype.kind not in 'iu'
            or any(n%2 == 0 for n in k.shape[1:]) or np.any(k < 0) or np.any(k > UNITS)
            or np.any(k.sum((1, 2)) != UNITS) or not 0. < movable <= .5
            or not isinstance(steps, int) or steps <= 0):
        raise ValueError("Expected two RGB8 images and four normalized integer shutters")
    initial = k.astype(np.float64)/UNITS
    floor = np.ceil((1.-movable)*k)/UNITS
    free = 1.-floor.sum((1, 2), keepdims=True)
    if np.any(free <= 0.):
        return k.copy()
    fixed = raw.astype(np.float32)/255.
    photo = pair.astype(np.float32).mean(axis=0)/255.
    fields = _weights(*raw.shape[:2]).astype(np.float32)
    ry, rx = k.shape[1]//2, k.shape[2]//2
    extended = cv2.copyMakeBorder(photo, ry, ry, rx, rx, cv2.BORDER_REFLECT_101)

    def objective(mass):
        err = photo-fixed
        for field, kernel in zip(fields, mass, strict=True):
            pred = cv2.filter2D(photo, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
            err += field[..., None]*(pred-photo)
        tail = err-err.clip(-.011, .011)
        return float(.5*np.mean(err**2+12.*tail**2, dtype=np.float64)), err+12.*tail

    best = current = initial
    score, slope = objective(current)
    rate = 1.
    for _ in range(steps):
        changes = []
        for field in fields:
            delta = np.ascontiguousarray(slope*field[..., None])
            correlation = cv2.matchTemplate(extended, delta, cv2.TM_CCORR)
            changes.append((correlation.astype(np.float64)-np.sum(delta*photo, dtype=np.float64))/photo.size)
        gradient = np.stack(changes)
        for _ in range(14):
            proposal = floor+free*_redistribute((current-rate*gradient-floor)/free)
            new_score, new_slope = objective(proposal)
            if new_score < score:
                break
            rate *= .5
        else:
            break
        current = best = proposal
        score, slope = new_score, new_slope
        rate *= 1.35
    return _quantize(best)

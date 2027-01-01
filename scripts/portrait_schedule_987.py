"""Schedule complementary portrait predictors using only the observed crop."""
import cv2
import numpy as np


def signature(source):
    """Summarize contrast, frequency decay and anisotropy across four face regions."""
    if source.shape != (512, 512, 3) or source.dtype != np.uint8:
        raise ValueError("Expected an aligned 512 px BGR crop")
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32)
    parts = []
    for cx, cy in ((192, 240), (320, 240), (256, 312), (256, 372)):
        x = gray[cy-48:cy+48, cx-56:cx+56]
        bands = [x]+[cv2.GaussianBlur(x, (0, 0), s) for s in (1., 2., 4., 8.)]
        rms = np.array([np.sqrt(np.mean((a-b)**2)+.04)
                        for a, b in zip(bands, bands[1:])])
        row = [np.log1p(x.std()), *np.diff(np.log(rms))]
        for signal in bands[1:4]:
            dy, dx = np.gradient(signal)
            energy = np.mean(dx*dx+dy*dy)+.01
            row.extend([np.mean(dx*dx-dy*dy)/energy, 2.*np.mean(dx*dy)/energy])
        parts.append(row)
    return np.r_[np.median(parts, axis=0), np.std(parts, axis=0)]


def neighbors(query, training):
    q, x = np.asarray(query, float), np.asarray(training, float)
    if (q.shape != (20,) or x.ndim != 2 or x.shape[1] != 20 or len(x) < 2
            or not np.isfinite(q).all() or not np.isfinite(x).all()):
        raise ValueError("Expected finite spectral features")
    z = (x-q)/np.maximum(.02, x.std(0))
    distance = np.minimum(z*z, 9.).mean(1)
    return np.exp(-2.*(distance-distance.min()))


def prioritize(hits, weights, count, *, anchor=False):
    """Greedily cover training frames, discounting hits already represented.

    The training item dimension can index individual heads or whole networks.
    Output is a compute order, without implying that views look distinct.
    """
    h, w = np.asarray(hits), np.asarray(weights, float)
    if (h.ndim != 3 or h.dtype != np.bool_ or h.shape[2] != 4 or w.shape != (len(h),)
            or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0)
            or type(count) is not int or not 1 <= count <= h.shape[1]):
        raise ValueError("Invalid scheduling problem")
    remaining = np.ones((len(h), 4), dtype=bool)
    order = []
    for _ in range(count):
        fresh = h & remaining[:, None]
        first = fresh.any(2) & remaining.all(1)[:, None]
        utility = w @ (fresh.sum(2)+2.*first)
        utility[order] = -np.inf
        j = 0 if anchor and not order else int(np.argmax(utility))
        order.append(j)
        remaining &= ~h[:, j]
    return order
"""Video-balanced ranking for a fixed bank of single-exposure candidates."""
import numpy as np


def features(inputs):
    x = np.asarray(inputs, dtype=float)
    if x.ndim != 3 or x.shape[2] != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite input-fit and stability pairs")
    if np.any((x < 0) | (x > 1)):
        raise ValueError("Expected unit scores")
    f, s = x.transpose(2, 0, 1)
    common = np.stack((f, s, f*s, s*s, (1-f)**2, s*s*f), axis=2)
    # Center within each input. Absolute quality varies a lot between videos.
    common -= common.mean(axis=1, keepdims=True)
    bias = np.broadcast_to(np.eye(x.shape[1]), (*x.shape[:2], x.shape[1]))
    return np.concatenate((common, .15*bias), axis=2)


def fit(inputs, hits, videos):
    x = features(inputs)
    h = np.asarray(hits)
    v = np.asarray(videos)
    if h.shape != (len(x), 4, x.shape[1]) or h.dtype != bool or v.shape != (len(x),):
        raise ValueError("Expected four boolean reference rows and a video per image")
    y = h.mean(1)
    y -= y.mean(1, keepdims=True)
    gram = np.eye(x.shape[-1])*.002
    rhs = np.zeros(x.shape[-1])
    for group in np.unique(v):
        use = v == group
        data = x[use].reshape(-1, x.shape[-1])
        gram += data.T@data/use.sum()
        rhs += data.T@y[use].ravel()/use.sum()
    return np.linalg.solve(gram, rhs)


def order(inputs, weights):
    x = features(inputs)
    w = np.asarray(weights)
    if w.shape != (x.shape[2],) or not np.isfinite(w).all():
        raise ValueError("Invalid selector weights")
    return np.argsort(-(x@w), axis=1, kind='stable')


def complement(hits, videos, count, anchor):
    """Greedy balanced coverage on training clips only, preserving an anchor."""
    h, v = np.asarray(hits), np.asarray(videos)
    if (h.ndim != 3 or h.shape[1] != 4 or h.dtype != bool or not len(h)
            or v.shape != (len(h),) or not 1 <= count <= h.shape[2]
            or not 0 <= anchor < h.shape[2]):
        raise ValueError("Invalid candidate bank or budget")
    _, group, size = np.unique(v, return_inverse=True, return_counts=True)
    w = 1./size[group]
    selected = [anchor]
    covered = h[:, :, anchor].copy()
    while len(selected) < count:
        gain = np.einsum('ijk,i->k', h & ~covered[:, :, None], w)
        gain[selected] = -1
        k = int(gain.argmax())
        if gain[k] <= 0:
            break
        selected.append(k)
        covered |= h[:, :, k]
    return selected

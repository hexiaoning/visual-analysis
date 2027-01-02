"""Transfer local temporal derivative filters, never pixels, across videos."""
import cv2
import numpy as np

from portrait_relative_motion_1069 import field


def basis(gray):
    if gray.shape != (512, 512) or gray.dtype != np.uint8:
        raise ValueError("expected aligned luminance")
    y = gray.astype('f')
    layers = []
    for s in (1.5, 5.):
        z = cv2.GaussianBlur(y, (0, 0), s)
        layers.extend(cv2.Sobel(z, -1, j, 1-j, scale=.125*s) for j in (1, 0))
        layers.append(z-cv2.GaussianBlur(z, (0, 0), 2*s))
    return np.stack(layers, axis=-1)


def learn(frames, support):
    """Fit a signed temporal slope per tile using four registered training times."""
    if frames.shape != (5, 512, 512) or support.shape != (512, 512):
        raise ValueError("expected one blur, four references and support")
    terms = basis(frames[0])
    first, early, late, last = frames[1:].astype('f')
    slope = .45*(last-first)+.15*(late-early)
    slope -= cv2.GaussianBlur(slope, (0, 0), 16.)
    def tiles(a):
        return a.reshape(16, 32, 16, 32, -1).transpose(0, 2, 1, 3, 4).reshape(16, 16, 1024, -1)
    mask = cv2.erode((support >= .999).astype('f'), np.ones((33, 33), 'uint8'))
    x = tiles(terms*mask[..., None])
    t = x.swapaxes(-1, -2)
    gram = t@x
    ridge = 100.+.025*np.trace(gram, axis1=-2, axis2=-1)
    params = np.linalg.solve(gram+ridge[..., None, None]*np.eye(6), t@tiles(slope*mask))
    return params[..., 0].astype('f')


def match(vector, paths, filters):
    """Motion direction is ambiguous, so align signs before averaging."""
    if (paths.ndim != 2 or paths.shape[1] != 2 or len(paths) < 4 or
            filters.shape != (len(paths), 16, 16, 6) or
            not np.isfinite(paths).all() or not np.isfinite(filters).all()):
        raise ValueError("invalid motion bank")
    sign = np.where(paths@vector < 0, -1., 1.).astype('f')
    cost = np.linalg.norm(paths*sign[:, None]-vector, axis=1)
    ids = np.argsort(cost)[:4]
    top = filters[ids]*sign[ids, None, None, None]
    return np.concatenate([top.mean(0, keepdims=True), top[:3]]), ids


def generate(raw, center, valid, paths, filters):
    vector = np.median(field(raw)[200:390, 150:362], axis=(0, 1))
    selected, ids = match(vector, paths, filters)
    terms = basis(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    out = [center]
    for params in selected:
        delta = (terms*cv2.resize(params, (512, 512), interpolation=cv2.INTER_LINEAR)).sum(-1)
        delta[valid < 1] = 0
        change = np.rint(28*np.tanh(delta/28)).astype('int16')[..., None]
        x = center.astype('int16')
        change = np.clip(change, -np.minimum(x, 255-x), np.minimum(x, 255-x))
        out.extend([(x-change).astype('uint8'), (x+change).astype('uint8')])
    return np.stack(out), ids.tolist()
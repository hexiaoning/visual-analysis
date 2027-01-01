"""Native pixel prediction with optional opponent-color edge evidence."""
import cv2
import numpy as np

from portrait_sensor_fit_997 import classify, training_targets, patches, CLASSES, D

WIDTH = D+50


def planes(image):
    if image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] != 3:
        raise ValueError("Expected BGR bytes")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(image.astype('f'))
    return classify(y), (patches(y), patches(r-g), patches(b-g))


def features(views, index):
    parts = []
    for i, p in enumerate(views):
        a = p if not i else p[..., 2:7, 2:7]
        x = a[index].reshape(-1, a.shape[-1]**2).astype('f')
        parts.append(x-x[:, x.shape[1]//2, None])
    return np.concatenate(parts, axis=1)


def moments(image, refs, seed):
    labels, views = planes(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = training_targets(np.stack([gray, *refs]))
    sl = np.s_[24+seed%3:-24:3, 24+seed//3%3:-24:3]
    c = labels[sl].ravel()
    data = np.column_stack((features(views, sl), target[sl].reshape(-1, 4)))
    result = np.zeros((CLASSES, WIDTH+4, WIDTH+4))
    for j in np.unique(c):
        v = data[c == j].astype(float)
        result[j] = v.T@v
    return result


def fit(stats):
    if stats.shape != (CLASSES, WIDTH+4, WIDTH+4) or not np.isfinite(stats).all():
        raise ValueError("Invalid color moments")
    stats = stats+.015*stats.mean(0)
    gram = stats[:, :WIDTH, :WIDTH]
    cross = stats[:, :WIDTH, WIDTH:]
    reg = .012*np.trace(gram[:, :D, :D], axis1=1, axis2=2)/D+1.e-5
    a = gram+reg[:, None, None]*np.eye(WIDTH)
    gray = np.linalg.solve(a[:, :D, :D], cross[:, :D])
    full = np.linalg.solve(a, cross)
    variance = (gray*(gram[:, :D, :D]@gray)).sum(1)
    truth = np.diagonal(stats[:, WIDTH:, WIDTH:], axis1=1, axis2=2)
    gain = np.clip(np.sqrt(truth.clip(0)/(variance.clip(0)+1.e-5)), 1., 3.)
    # Both use exactly the same amplification and regularization.
    return np.concatenate((np.pad(gray, ((0, 0), (0, WIDTH-D), (0, 0))), full),
                          axis=2).astype('f'), gain.astype('f')


def predict(image, weights, gain):
    if (weights.shape != (CLASSES, WIDTH, 8) or gain.shape != (CLASSES, 4)
            or not np.isfinite(weights).all() or not np.isfinite(gain).all()):
        raise ValueError("Invalid filter bank")
    labels, views = planes(image)
    order = np.argsort(labels.ravel())
    bounds = np.searchsorted(labels.ravel()[order], np.arange(CLASSES+1))
    out = np.empty((*labels.shape, 8), 'f')
    for j in range(CLASSES):
        for start in range(bounds[j], bounds[j+1], 8192):
            idx = np.divmod(order[start:min(start+8192, bounds[j+1])], labels.shape[1])
            out[idx] = features(views, idx)@weights[j]
    return out.reshape(*labels.shape, 2, 4), gain[labels]


def preserve(raw, anchor):
    """Preserve the observed contour while injecting a fraction of predicted detail."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, anchor)):
        raise ValueError("Expected two aligned byte crops")
    y, a = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (raw, anchor)]
    result = []
    for sigma, fraction in ((6., .15), (10., .25), (15., .35), (24., .45)):
        # Boost the input's broader band. Add only high-frequency innovation.
        base = .65*(y-cv2.GaussianBlur(y, (0, 0), sigma))
        d = a-y
        extra = fraction*(d-cv2.GaussianBlur(d, (0, 0), 1.55))
        out = raw.astype('f')+(base+extra)[..., None]
        result.append(np.rint(out).clip(0, 255).astype('uint8'))
    return np.stack(result)


def global_contrast(raw, anchor):
    """Keep affine contrast in the central face, taper to original at margins."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, anchor)):
        raise ValueError("Expected two aligned byte crops")
    y, a = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (raw, anchor)]
    v, u = np.indices(y.shape, dtype='f')
    taper = np.clip(np.minimum(224.-abs(u-256), 209.-abs(v-300))/64., 0., 1.)
    roi = y[180:430, 116:396]
    center = .5*(float(roi.min())+float(roi.max()))
    lo, hi = raw.min(2).astype('f'), raw.max(2).astype('f')
    outputs = []
    for gain, mix in ((1.55, .32), (1.55, .55), (1.7, .48), (1.85, .72)):
        d = a-y
        high = d-cv2.GaussianBlur(d, (0, 0), 1.55)
        change = (gain-1.)*(y-center)+mix*high
        # Choose the offset closest to zero that keeps the central region in gamut.
        patch = np.s_[180:430, 116:396]
        low = -(lo+change)[patch].min()
        upper = 255.-(hi+change)[patch].max()
        offset = np.clip(0., low, upper) if low <= upper else (low+upper)*.5
        out = raw.astype('f')+((change+offset)*taper)[..., None]
        outputs.append(np.rint(out).clip(0, 255).astype('uint8'))
    return np.stack(outputs)
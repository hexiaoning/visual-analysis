"""Predict local residual motion of an existing single-image reconstruction."""
import cv2
import numpy as np

from portrait_register_1019 import displace
from portrait_motion_modes_1017 import deform


def describe(raw, prior):
    """A local cost volume, structure tensors, and a bidirectional displacement."""
    def gray(x):
        if x.shape != (512, 512, 3) or x.dtype != np.uint8:
            raise ValueError("expected 512px BGR8 image")
        return cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (128, 128),
                          interpolation=cv2.INTER_AREA).astype('f')

    def small(x):
        return cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)

    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    a, b = gray(raw), gray(prior)
    flow = small(displace(raw, prior))
    terms = [flow, small(displace(prior, raw))]
    for x in (a, b):
        for sigma in (.7, 2.):
            smoothed = blur(x, sigma)
            dx, dy = [cv2.Sobel(smoothed, -1, j, 1-j, scale=.125) for j in (1, 0)]
            components = np.stack([dx*dx, dy*dy, dx*dy], axis=-1)
            tensor = small(blur(components, 2.))
            terms.append(tensor / (1. + tensor[..., :2].sum(-1, keepdims=True)))
    for sigma in (.65, 1.8):
        def norm(x):
            y = blur(x, sigma) - blur(x, sigma*3.)
            return y / np.sqrt(blur(y*y, 3.) + .5)
        x, y = norm(a), norm(b)
        padded = cv2.copyMakeBorder(y, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        costs = [small(blur(x*padded[j:j+128, i:i+128], 2.))
                 for j in range(0, 9, 2) for i in range(0, 9, 2)]
        terms.append(np.stack(costs, axis=-1))
    return np.concatenate(terms, axis=-1)

def targets_for_training(fields):
    """One center and two local covariance columns, invariant to exposure order."""
    if fields.shape != (4, 32, 32, 2) or not np.isfinite(fields).all():
        raise ValueError("expected four finite registration fields")
    mean = fields.mean(axis=0)
    diff = fields - mean
    # Neighbouring parts can move in opposite directions. Use a broad
    # average as the orientation cue, not the sign of a single flow sample.
    cue = np.stack([cv2.GaussianBlur(a, (0, 0), 3.) for a in diff])
    cue /= np.sqrt((cue*cue).mean(axis=0) + .25)
    axes = np.einsum("nhwc,nhwd->hwdc", diff, cue) / 4.
    return np.concatenate([mean, axes.reshape(32, 32, 4)], axis=-1)


def _design(d):
    # Add spatial context without joining opposite sides at image boundaries.
    z = d[..., :4]
    smooth = np.stack([cv2.GaussianBlur(z, (0, 0), s) for s in (1., 3., 7.)], axis=2)
    contrasts = (d[..., 4:7] - d[..., 10:13])
    cross = (z[..., None] * contrasts[..., None, :]).reshape(32, 32, 12)
    return np.concatenate([d, smooth.reshape(32, 32, 12), cross], axis=-1)


def fit(samples):
    """Train using (descriptor, training fields) from disjoint videos only."""
    features, labels = [], []
    for d, fields in samples:
        if d.shape != (32, 32, 66) or not np.isfinite(d).all():
            raise ValueError("invalid cost volume")
        features.append(_design(d)[8:28, 6:26])
        labels.append(targets_for_training(fields)[8:28, 6:26])
    if len(labels) < 2:
        raise ValueError("too few training samples")
    x = np.concatenate(features).reshape(-1, 90).astype('d')
    y = np.concatenate(labels).reshape(-1, 6).astype('d')
    mu, sd = x.mean(0), x.std(0).clip(.01)
    z = (x - mu)/sd
    w = np.linalg.solve(z.T @ z + .09 * len(z) * np.eye(z.shape[1]), z.T @ y)
    return (w/sd[:, None]).astype('f'), (y.mean(0) - (mu/sd) @ w).astype('f')


def predict(prior, d, model):
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError("expected BGR8 prior")
    if d.shape != (32, 32, 66) or not np.isfinite(d).all():
        raise ValueError("invalid cost volume")
    w, bias = model
    fields = (_design(d) @ w + bias).reshape(32, 32, 3, 2)
    center, dx, dy = [fields[:, :, j].copy() for j in range(3)]
    yy, xx = np.indices((512, 512), dtype='f')
    taper = np.clip(np.minimum.reduce([xx, yy, 511-xx, 511-yy])/80., 0., 1.)
    result = [prior]
    for field in (center, center+dx, center-dx, center+dy, center-dy):
        field = cv2.GaussianBlur(field, (0, 0), .8)
        delta = cv2.resize(field, (512, 512), interpolation=cv2.INTER_CUBIC)
        delta *= (taper * np.minimum(1., 14./np.maximum(.01, np.linalg.norm(delta, axis=2))))[..., None]
        result.append(deform(prior, delta))
    return np.stack(result)
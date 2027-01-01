"""Estimate local inter-frame variation from a single grayscale observation."""
import cv2
import numpy as np


def pooling(x):
    return cv2.boxFilter(x, -1, (25, 25))


def features(y):
    if y.ndim != 2 or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Expected one finite luminance plane")
    values = [np.ones_like(y), pooling(y)/128.]
    last = y
    for sigma in (1., 2.5, 6., 12.):
        smooth = cv2.GaussianBlur(y, (0, 0), sigma)
        values.append(np.log1p(pooling((last-smooth)**2)))
        last = smooth
    for a, b in zip(values[2:5], values[3:6]):
        values.append(np.tanh(a-b))
    dx, dy = [cv2.Sobel(y, -1, j, 1-j, scale=.125) for j in (0, 1)]
    a, b, c = pooling(dx*dx), pooling(dy*dy), pooling(dx*dy)
    values.append(np.sqrt((a-b)**2+4*c*c)/(a+b+1.))
    return np.stack(values, axis=-1)


def spread(views):
    """High-pass temporal variance removes most global exposure changes."""
    if views.ndim != 3 or len(views) != 4 or views.dtype != np.float32:
        raise ValueError("Expected four luminance planes")
    detail = np.stack([y-cv2.GaussianBlur(y, (0, 0), 6.) for y in views])
    return pooling(detail.var(0))


def observations(stack):
    x = features(stack[0])[16:-16:12, 16:-16:12].reshape(-1, 10)
    y = np.log1p(spread(stack[1:]))[16:-16:12, 16:-16:12].ravel()
    return x, y


def adjust(center, views, weights):
    """Use estimated variance to correct local spread, preserving the mean."""
    if weights.shape != (10,) or not np.isfinite(weights).all() or views.shape != (5, *center.shape):
        raise ValueError("Expected five maps and ten coefficients")
    prediction = np.clip(features(center) @ weights, 0., 6.)
    gain = np.exp(.5*(prediction-np.log1p(spread(views[1:]))))
    gain = cv2.GaussianBlur(gain.clip(.65, 3.).astype('f'), (0, 0), 6.)
    return views[0]+gain*(views[1:]-views[1:].mean(0)), gain


def base_variation(views):
    smooth = np.stack([cv2.GaussianBlur(y, (0, 0), 6.) for y in views])
    return smooth-smooth.mean(0)


def split_adjust(center, views, weights, low_weights):
    """Model broad shadows separately so skin texture need not change with them."""
    adjusted, gain = adjust(center, views, weights)
    low = base_variation(views[1:])
    target = np.clip(features(center) @ low_weights, 0., 6.)
    raw = np.sqrt(np.maximum(0., np.expm1(target))/(pooling(low.var(0))+.0625))
    wide = cv2.GaussianBlur(raw.clip(.5, 10.).astype('f'), (0, 0), 6.)
    return adjusted+(wide-gain)*low

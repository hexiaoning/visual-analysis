"""Warp and fit a coherent tinted layer under a quantized observation."""

import cv2
import numpy as np


def warp_optical_layer(image, matte, transform, size):
    """Return the warped opacity and premultiplied BGR without leaking edge colors."""
    color = np.asarray(image, dtype=np.float32)
    alpha = np.asarray(matte, dtype=np.float32)
    affine = np.asarray(transform, dtype=np.float64)
    if (alpha.ndim != 2 or not alpha.size or color.shape != alpha.shape + (3,)
            or not np.isfinite(alpha).all() or np.any((alpha < 0.) | (alpha > 1.))
            or not np.isfinite(color).all() or np.any((color < 0.) | (color > 255.))
            or affine.shape != (2, 3) or not np.isfinite(affine).all()
            or any(type(side) is not int or side <= 0 for side in size) or len(size) != 2):
        raise ValueError("Expected a BGR source, bounded alpha and a finite affine transform")
    premultiplied = color * alpha[..., None]
    packed = np.concatenate((premultiplied, alpha[..., None]), axis=2)
    warped = cv2.warpAffine(packed, affine, tuple(size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped[..., 3], warped[..., :3]


def fit_optical_tint(observation, fixed, opacity, weights, gain, *, neutral=16.):
    """Fit constant BGR tint to a stack of fixed renders plus linear opacity.

    Candidate means have the form fixed + opacity * tint before exposure.
    For ties, prefer the feasible tint closest to neutral. Report sensor RMS.
    """
    raw = np.asarray(observation)
    base = np.asarray(fixed, dtype=np.float64)
    matte = np.asarray(opacity, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    if (raw.ndim != 3 or raw.shape[2] != 3 or not raw.size or raw.dtype != np.uint8
            or base.ndim != 4 or base.shape[1:] != raw.shape or not len(base) or not np.isfinite(base).all()
            or matte.shape != base.shape[:-1] or not np.isfinite(matte).all() or np.any((matte < 0.) | (matte > 1.))
            or np.any((base < 0.) | (base + 255. * matte[..., None] > 255. + 1.e-4))
            or weight.shape != raw.shape[:2] or not np.isfinite(weight).all()
            or weight.min() < 0. or weight.max() <= 0.
            or not np.isfinite(gain) or gain <= 0. or not np.isfinite(neutral) or not 0. <= neutral <= 255.):
        raise ValueError("Expected bounded observation, layer means, weights, gain and neutral tint")

    mass = weight[None, ..., None]
    signal = base * gain
    response = matte[..., None] * gain
    low = np.where(raw == 0, -np.inf, raw - .5)
    high = np.where(raw == 255, np.inf, raw + .5)
    active = (response > 0.) & (mass > 0.)
    low_edge = np.divide(low - signal, response, where=active, out=np.full_like(signal, -np.inf))
    high_edge = np.divide(high - signal, response, where=active, out=np.full_like(signal, np.inf))
    feasible_low = np.maximum(0., low_edge.max(axis=(1, 2)))
    feasible_high = np.minimum(255., high_edge.min(axis=(1, 2)))
    left = np.zeros_like(feasible_low)
    right = np.full_like(feasible_high, 255.)
    derivative_weight = response * mass
    for _ in range(26):
        middle = (left + right) * .5
        values = signal + response * middle[:, None, None, :]
        residual = values - np.clip(values, low, high)
        direction = np.sum(derivative_weight * residual, axis=(1, 2))
        left = np.where(direction < 0., middle, left)
        right = np.where(direction >= 0., middle, right)
    tint = np.where(feasible_low <= feasible_high, np.clip(neutral, feasible_low, feasible_high), (left + right) * .5)
    values = signal + response * tint[:, None, None, :]
    residual = values - np.clip(values, low, high)
    error = np.sqrt(np.sum(mass * residual**2, axis=(1, 2, 3)) / (3. * weight.sum()))
    return tint, error

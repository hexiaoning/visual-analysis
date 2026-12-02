"""Condition portrait proposals on exact camera quantization intervals."""

import numpy as np


def sensor_proxy_means(camera, observation, clipped_fractions=.5):
    """Choose one attainable channel mean per sensor block.

    Interior codes retain the midpoint of their integer sum interval.
    For clipped codes, fractions locate a proposal between the inclusive
    bounds. Every returned sum is integral and can reproduce the code.
    """
    obs = np.asarray(observation)
    lower, upper = camera.bounds(obs)
    fractions = np.asarray(clipped_fractions, dtype=np.float64)
    if (fractions.shape not in ((), obs.shape) or not np.isfinite(fractions).all()
            or np.any(fractions < 0.) or np.any(fractions > 1.) or np.any(lower > upper)):
        raise ValueError("Expected feasible camera bins and fractions in [0, 1]")
    location = np.where((obs == 0) | (obs == 255), fractions, .5)
    chosen = lower + np.rint((upper - lower) * location).astype(np.int64)
    return chosen / (camera.scale ** 2)


def sensor_clipping_features(observation, gain):
    """Extract local color and clipping features from a positive-exposure observation."""
    import cv2

    raw = np.asarray(observation)
    if (raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype != np.uint8 or not raw.size
            or not np.isfinite(float(gain)) or gain <= 0):
        raise ValueError("Expected a nonempty BGR8 observation and a positive exposure")
    center = np.clip((raw.astype(np.float32) / 255.) / float(gain), 0., 1.)
    local = cv2.blur(center, (3, 3))
    wide = cv2.blur(center, (5, 5))
    kernel = np.ones((3, 3), np.uint8)
    span = cv2.dilate(center, kernel) - cv2.erode(center, kernel)
    h, w = center.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    x = (x + .5) / w - .5
    y = (y + .5) / h - .5
    clipping = (raw == 255).astype(np.float32)
    xy_and_gain = np.stack((x, y, np.full_like(x, float(gain))), axis=-1)
    return np.concatenate((center, local, wide, span, clipping, xy_and_gain, np.square(center),
                           center - local, np.abs(center - wide)), axis=-1)


def learned_clipping_fractions(observation, gain, centers, coefficients):
    """Predict locations inside the clipped channel intervals from local color."""
    raw = np.asarray(observation)
    features = sensor_clipping_features(raw, gain)
    offsets = np.asarray(centers, dtype=np.float32)
    slopes = np.asarray(coefficients, dtype=np.float32)
    if (offsets.shape != (2, 3) or slopes.shape != (2, 3, features.shape[-1])
            or not np.isfinite(offsets).all() or not np.isfinite(slopes).all()):
        raise ValueError("Expected a finite clipping regression for both ends and all three channels")
    result = np.full(raw.shape, .5, np.float32)
    for code, intercept, transform in zip((0, 255), offsets, slopes, strict=True):
        for channel in range(3):
            clipped = raw[..., channel] == code
            if clipped.any():
                prediction = intercept[channel] + features[clipped] @ transform[channel]
                result[..., channel][clipped] = np.clip(prediction, 0., 1.)
    return result

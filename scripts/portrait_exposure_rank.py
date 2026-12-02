"""Rank a finite exposure bank using only a quantized portrait observation."""

from fractions import Fraction
from numbers import Integral

import numpy as np

from portrait_preimage import BlockMeanCamera


def exposure_features(observation):
    raw = np.asarray(observation)
    if raw.ndim != 3 or raw.shape[:2] not in ((16, 16), (32, 32)) or raw.shape[2] != 3 or raw.dtype != np.uint8:
        raise ValueError("Expected a 16 or 32 pixel square BGR8 observation")
    values = raw.astype(np.float32) / 255.
    h, w = values.shape[:2]
    pixels = values.reshape(-1, 3)
    luminance = values @ np.array([.114, .587, .299], np.float32)
    center = luminance[h//4:3*h//4, w//4:3*w//4]
    details = np.concatenate([np.abs(np.diff(luminance, axis=i)).ravel() for i in (0, 1)])
    return np.concatenate((pixels.mean(axis=0), pixels.std(axis=0), (pixels == 1.).mean(axis=0),
                           (pixels < 4/255).mean(axis=0), pixels.max(axis=0),
                           np.quantile(luminance, (.05, .15, .35, .5, .65, .85, .95)),
                           [center.mean(), center.std(), luminance.mean(), details.mean(), details.std()]
                           )).astype(np.float32)


def rank_exposure_cameras(observation, scale, gains, offset, slopes, *, limit):
    """Return up to limit physically feasible zero-offset cameras in score order."""
    features = exposure_features(observation)
    rates = tuple(Fraction(str(x)) for x in gains)
    inter = np.asarray(offset, dtype=np.float32)
    matrix = np.asarray(slopes, dtype=np.float32)
    if (not rates or len(set(rates)) != len(rates) or any(gain <= 0 for gain in rates)
            or inter.shape != (len(rates),) or matrix.shape != (len(features), len(rates))
            or not np.isfinite(inter).all() or not np.isfinite(matrix).all()
            or isinstance(limit, (bool, np.bool_)) or not isinstance(limit, Integral) or limit < 1):
        raise ValueError("Expected distinct positive gains, finite ranking coefficients and a positive limit")
    scores = features @ matrix + inter
    cameras = []
    for j in np.argsort(-scores, kind="stable"):
        camera = BlockMeanCamera(scale, rates[j])
        lower, upper = camera.bounds(observation)
        if np.all(lower <= upper):
            cameras.append(camera)
            if len(cameras) == limit:
                break
    if not cameras:
        raise ValueError("None of the exposure model's cameras can reproduce the observation")
    return cameras

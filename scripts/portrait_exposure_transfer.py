"""Reuse a portrait proposal at another plausible exposure."""

from fractions import Fraction
from numbers import Rational

import numpy as np


def transfer_exposure(camera, observation, proposal, source_gain):
    """Preserve the model's predicted capture colors before enforcing exact replay."""
    source = np.asarray(proposal)
    if source.dtype != np.uint8 or not isinstance(source_gain, Rational) or source_gain <= 0:
        raise ValueError("Expected an RGB8 proposal and a positive rational source gain")
    if camera.gain <= 0 or camera.offset != 0:
        raise ValueError("Exposure transfer requires a positive destination gain and zero offset")
    ratio = Fraction(source_gain) / camera.gain
    palette = np.array([min(255, round(value * ratio)) for value in range(256)], dtype=np.uint8)
    return camera.project_smooth(observation, palette[source])


def _bounded_row_projection(values, denominator, targets):
    """Shift and round each row, dividing the last equal-cost moves by pixel order."""
    low = -values.max(axis=1)
    high = 255 * denominator - values.min(axis=1)
    pixel_limit = values.shape[1] * 255
    while np.any(high - low > 1):
        trial = low + (high - low) // 2
        trial_rows = np.clip((values + trial[:, None]) // denominator, 0, 255)
        fits = trial_rows.sum(axis=1, dtype=np.int64) <= targets
        moving = high - low > 1
        low = np.where(moving & fits, trial, low)
        high = np.where(moving & ~fits, trial, high)
    rounded = np.clip((values + low[:, None]) // denominator, 0, 255)
    up = (values + (low + 1)[:, None]) // denominator
    movable = (rounded < 255) & (up > rounded)
    remaining = targets - rounded.sum(axis=1, dtype=np.int64)
    result = rounded + (movable & (np.cumsum(movable, axis=1) <= remaining[:, None]))
    # At the right endpoint all entries are saturated, so no tie division is needed.
    return np.where((targets == pixel_limit)[:, None], 255, result)


def transfer_exposure_minimum_edit(camera, observation, proposal, source_gain):
    """Minimize squared edits from unclipped exposure-scaled RGB under exact replay."""
    source = np.asarray(proposal)
    obs = np.asarray(observation)
    if (source.dtype != np.uint8 or not isinstance(source_gain, Rational) or source_gain <= 0
            or camera.gain <= 0 or camera.offset != 0):
        raise ValueError("Expected an RGB8 proposal, positive gains and zero destination offset")
    if obs.ndim != 3 or source.shape != (obs.shape[0] * camera.scale, obs.shape[1] * camera.scale, 3):
        raise ValueError("Proposal dimensions must match the observation and camera")

    ratio = Fraction(source_gain) / camera.gain
    a, b = ratio.numerator, ratio.denominator
    if max(a, b) > np.iinfo(np.int64).max // 4096:
        raise ValueError("Exposure ratio terms exceed the supported integer range")
    lower, upper = camera.bounds(obs)
    if np.any(lower > upper):
        raise ValueError("Observation has no RGB8 preimage under this camera")
    # The scaled numerator embeds half-up rounding. A unit increase in shift
    # crosses only equal marginal costs and changes any coordinate by at most one.
    preferred = camera.blocks(source).astype(np.int64) * (2 * a) + b
    denominator = 2 * b
    pixels = np.clip(preferred // denominator, 0, 255).astype(np.uint8)
    sums = pixels.sum(axis=1, dtype=np.int64)
    target = np.clip(sums, lower.ravel(), upper.ravel())
    changed = np.flatnonzero(sums != target)
    batch = max(1, 420_000 // preferred.shape[1])
    for start in range(0, len(changed), batch):
        indices = changed[start:start + batch]
        pixels[indices] = _bounded_row_projection(preferred[indices], denominator, target[indices])
    return camera.image(pixels, obs.shape)

"""Preserve local pixel differences under exact block-average replay."""

from numbers import Integral

import numpy as np


def fit_guarded_rgb_shift(camera, observation, proposal, guard):
    """Find one integer offset shared by all guarded pixels and RGB channels.

    The offset preserves every pixel difference within the guard, including
    differences between channels. A returned interval is inclusive. If there
    is no feasible shift, the function returns None for both values.
    """
    pixels = np.asarray(proposal)
    mask = np.asarray(guard)
    observed = np.asarray(observation)
    scale = camera.scale
    count_per_block = scale**2
    lower, upper = camera.bounds(observed)
    height, width = observed.shape[:2]
    if (pixels.shape != (height*scale, width*scale, 3)
            or mask.shape != pixels.shape[:2] or mask.dtype != np.bool_ or not mask.any()):
        raise ValueError("Expected camera-sized pixels and a nonempty boolean guard")
    rows = camera.blocks(pixels).reshape(height*width, 3, count_per_block)
    if np.any(lower > upper):
        return None, None
    locked = mask.reshape(height, scale, width, scale).transpose(0, 2, 1, 3).reshape(-1, count_per_block)
    touched = locked.any(axis=1)
    locked = locked[touched]
    rows = rows[touched]
    count = locked.sum(axis=1, dtype=np.int64)[:, None]
    free = count_per_block - count
    fixed = rows.sum(axis=2, where=locked[:, None, :], dtype=np.int64)
    sums = rows.sum(axis=2, dtype=np.int64)
    low = lower.reshape(-1, 3)[touched]
    high = upper.reshape(-1, 3)[touched]

    chosen = pixels[mask]
    minimum = max(-int(chosen.min()), int((-np.floor_divide(fixed + 255*free - low, count)).max()))
    maximum = min(255 - int(chosen.max()), int(np.floor_divide(high - fixed, count).min()))
    if minimum > maximum:
        return None, None

    # Continuous per-block free-pixel offsets give a lower bound on pixel
    # correction energy. The exact integer projection remains a separate step.
    options = np.arange(minimum, maximum + 1, dtype=np.int64)
    shifted = sums[None] + options[:, None, None] * count[None]
    repair = shifted - np.clip(shifted, low, high)
    energy = np.sum(repair.astype(np.float64)**2 / np.maximum(free, 1), axis=(1, 2))
    energy += float(chosen.size) * options**2
    # Break objective ties toward the smaller change.
    best = np.lexsort((options, np.abs(options), energy))[0]
    return int(options[best]), (minimum, maximum)


def project_guarded_rgb_shift(camera, observation, proposal, guard, offset):
    """Replay exactly while holding the guarded patch at its shared RGB offset."""
    pixels = np.asarray(proposal).copy()
    mask = np.asarray(guard)
    if (mask.shape != pixels.shape[:2] or mask.dtype != np.bool_ or pixels.dtype != np.uint8
            or isinstance(offset, (bool, np.bool_)) or not isinstance(offset, Integral)
            or not -255 <= offset <= 255):
        raise ValueError("Expected RGB8 pixels, a matching boolean guard, and an RGB8 shift")
    shifted = pixels[mask].astype(np.int16) + int(offset)
    if np.any((shifted < 0) | (shifted > 255)):
        raise ValueError("Guarded shift exceeds the RGB8 range")
    pixels[mask] = shifted
    return camera.project_smooth(observation, pixels, preserve=mask)

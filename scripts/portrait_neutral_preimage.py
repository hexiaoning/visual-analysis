"""Fit a color-preserving brightness field before repairing camera residuals."""

from fractions import Fraction
from numbers import Integral

import cv2
import numpy as np


def neutral_block_sums(source, lower, upper, dark, light):
    """Choose feasible common integer shifts minimizing residual block-sum energy."""
    source, lower, upper, dark, light = [np.asarray(x, dtype=np.int64) for x in
                                         (source, lower, upper, dark, light)]
    if (source.ndim != 3 or not source.size or source.shape[-1] != 3
            or lower.shape != source.shape or upper.shape != source.shape
            or dark.shape != source.shape[:2] or light.shape != dark.shape
            or np.any(lower > upper) or np.any(dark > 0) or np.any(light < 0)):
        raise ValueError("Expected channel sum intervals and feasible common-shift bounds")
    lower = lower - source
    upper = upper - source
    exact_low = np.maximum(dark, lower.max(axis=-1))
    exact_high = np.minimum(light, upper.min(axis=-1))
    left, right = dark.copy(), light.copy()
    while np.any(left < right):
        probe = (left + right) // 2
        value = probe[..., None]
        current = value - np.clip(value, lower, upper)
        value = value + 1
        after = value - np.clip(value, lower, upper)
        increasing = np.sum(after**2-current**2, axis=-1) >= 0
        left = np.where(~increasing & (left < right), probe + 1, left)
        right = np.where(increasing & (left < right), probe, right)
    return np.where(exact_low <= exact_high, np.clip(0, exact_low, exact_high), left)


def _tiles(values, side):
    height, width = values.shape
    return values.reshape(height//side, side, width//side, side).transpose(0, 2, 1, 3).reshape(-1, side**2)


def _balance_rows(seed, lower, upper, target):
    prior = seed.astype(np.int16)
    difference = target - prior.sum(axis=1, dtype=np.int64)
    direction = np.where(difference >= 0, 1, -1).astype(np.int16)[:, None]
    capacity = np.where(direction > 0, upper - prior, prior - lower)
    needed = abs(difference)
    level = np.zeros((len(prior), 1), dtype=np.int16)
    for step in (128, 64, 32, 16, 8, 4, 2, 1):
        trial = level + step
        fits = np.minimum(capacity, trial).sum(axis=1, dtype=np.int64) <= needed
        level = np.where(fits[:, None], trial, level)
    moves = np.minimum(capacity, level)
    remaining = needed - moves.sum(axis=1, dtype=np.int64)
    room = capacity > level
    moves += room & (np.cumsum(room, axis=1) <= remaining[:, None])
    return prior + moves * direction


def symmetric_neutral_offset(camera, image, draft, weight, *, limit, smoothing=0):
    """Fit a shared signed RGB offset valid in either direction with zero block sums."""
    image = np.asarray(image)
    draft = np.asarray(draft, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    side = camera.scale
    if (image.ndim != 3 or not image.size or image.shape[-1] != 3 or image.dtype != np.uint8
            or any(size % side for size in image.shape[:2])
            or draft.shape != image.shape[:2] or weight.shape != draft.shape
            or not np.isfinite(draft).all() or not np.isfinite(weight).all()
            or weight.min() < 0. or weight.max() > 1.
            or isinstance(limit, (bool, np.bool_)) or not isinstance(limit, Integral) or not 0 <= limit <= 127
            or isinstance(smoothing, (bool, np.bool_)) or not isinstance(smoothing, Integral) or smoothing < 0):
        raise ValueError("Expected a block-aligned BGR8 image, finite field, unit weights and limit in [0, 127]")

    headroom = np.minimum(image.min(axis=2), 255 - image.max(axis=2))
    headroom = np.minimum(headroom, np.ceil(weight * int(limit))).astype(np.int16)
    capacity = _tiles(headroom, side)
    weights = _tiles(weight, side)
    wanted = np.clip(draft, -255., 255.) * weight
    total = weights.sum(axis=1, keepdims=True)
    mean = np.divide(_tiles(wanted, side).sum(axis=1, keepdims=True), total,
                     out=np.zeros_like(total), where=total > 0.)
    height, width = draft.shape
    if smoothing:
        small = (height//side, width//side)
        density = total.reshape(small) / side**2
        field = mean.reshape(small)
        for _ in range(smoothing):
            blurred = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
            floating = np.clip(wanted - weight * blurred, -headroom, headroom)
            error = floating.reshape(small[0], side, small[1], side).mean(axis=(1, 3))
            correction = np.divide(error, density, out=np.zeros_like(error), where=density > 0.)
            if np.max(np.abs(error)) < .02:
                break
            field = np.clip(field + .75 * correction, -255., 255.)
        before_repair = _tiles(floating, side)
    else:
        before_repair = _tiles(wanted, side) - weights * mean
    seed = np.clip(np.rint(before_repair), -capacity, capacity).astype(np.int16)
    offsets = _balance_rows(seed, -capacity, capacity, np.zeros(len(seed), dtype=np.int64))
    return offsets.reshape(height//side, width//side, side, side).transpose(0, 2, 1, 3).reshape(draft.shape)


def project_neutral_first(camera, observation, proposal, *, iterations=32):
    """Return the exact preimage and the intermediate color-preserving raster.

    The first stage changes each pixel by a single integer offset shared by all
    color channels. After choosing optimal block shifts, smooth and quantize
    that field without clipping individual channels. Use the nearest admissible
    channel sums for the remaining chromatic repair.
    """
    obs = np.asarray(observation)
    image = np.asarray(proposal)
    side = camera.scale
    if (obs.ndim != 3 or not obs.size or obs.shape[-1] != 3 or obs.dtype != np.uint8
            or image.dtype != np.uint8 or image.shape != (obs.shape[0]*side, obs.shape[1]*side, 3)
            or not isinstance(iterations, Integral) or isinstance(iterations, bool) or iterations < 1):
        raise ValueError("Expected matching BGR8 rasters and a positive iteration count")
    lower, upper = camera.bounds(obs)
    if np.any(lower > upper):
        raise ValueError("Observation has no RGB8 preimage under this camera")
    source = camera.blocks(image).sum(axis=1, dtype=np.int64).reshape(obs.shape)
    if np.all((source >= lower) & (source <= upper)):
        return image.copy(), image.copy()

    minimum = -image.min(axis=2).astype(np.int16)
    maximum = 255 - image.max(axis=2).astype(np.int16)
    lo, hi = _tiles(minimum, side), _tiles(maximum, side)
    height, width = obs.shape[:2]
    dark = lo.sum(axis=1, dtype=np.int64).reshape(height, width)
    light = hi.sum(axis=1, dtype=np.int64).reshape(height, width)
    target = neutral_block_sums(source, lower, upper, dark, light)
    wanted = (target / (side**2)).astype(np.float32)
    field = wanted.copy()
    for _ in range(iterations):
        floating = cv2.resize(field, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        floating = np.clip(floating, minimum, maximum)
        measured = cv2.resize(floating, (width, height), interpolation=cv2.INTER_AREA)
        error = wanted - measured
        if np.max(np.abs(error)) <= .015:
            break
        field = np.clip(field + .86 * error, -255., 255.)
    seed = _tiles(np.floor(floating + .5), side)
    correction = _balance_rows(seed, lo, hi, target.ravel())
    if not np.array_equal(correction.sum(axis=1, dtype=np.int64), target.ravel()):
        raise ArithmeticError("Common integer shifts do not meet their block sums")
    offset = correction.reshape(height, width, side, side).transpose(0, 2, 1, 3).reshape(image.shape[:2])
    neutral = (image.astype(np.int16) + offset[..., None]).astype(np.uint8)
    post = source + target[..., None]
    exact = np.clip(post, lower, upper)
    if np.array_equal(post, exact):
        return neutral.copy(), neutral
    return camera.project_smooth_sum_intervals(neutral, exact, exact), neutral


def mix_exact_preimages(camera, observation, first, second, weight):
    """Blend two exact images, rounding within each admissible block interval."""
    amount = Fraction(weight)
    observation = np.asarray(observation)
    a, b = np.asarray(first), np.asarray(second)
    if (not 0 <= amount <= 1 or amount.denominator > 1_000_000 or a.shape != b.shape
            or not camera.contains(observation, a) or not camera.contains(observation, b)):
        raise ValueError("Expected two preimages under the same camera and a bounded rational weight")
    if amount == 0:
        return a.copy()
    if amount == 1:
        return b.copy()
    n, d = amount.numerator, amount.denominator
    values = (d-n)*camera.blocks(a).astype(np.int64) + n*camera.blocks(b).astype(np.int64)
    rounded, fraction = np.divmod(values, d)
    targets = (values.sum(axis=1, dtype=np.int64)+d//2)//d
    lower, upper = camera.bounds(observation)
    targets = np.clip(targets, lower.ravel(), upper.ravel())
    extra = targets-rounded.sum(axis=1, dtype=np.int64)
    order = np.argsort(-fraction, axis=1, kind='stable')
    increase = np.arange(values.shape[1])[None, :] < extra[:, None]
    np.put_along_axis(rounded, order, np.take_along_axis(rounded, order, axis=1)+increase, axis=1)
    return camera.image(rounded, observation.shape)

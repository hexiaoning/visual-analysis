"""Estimate a bounded style step from measured shape and camera responses."""

from numbers import Real

import numpy as np


def _censored_sensor(observation, replay_weight):
    target = np.asarray(observation, dtype=np.float64)
    if (not target.size or not np.isfinite(target).all() or np.any(target < 0.) or np.any(target > 255.)
            or not isinstance(replay_weight, Real) or not np.isfinite(replay_weight) or replay_weight < 0.):
        raise ValueError('Expected finite sensor values in [0, 255] and a nonnegative replay weight')
    low = np.where(target == 0., -np.inf, target - .5)
    high = np.where(target == 255., np.inf, target + .5)
    weight = replay_weight / (255. ** 2 * target.size)
    return low, high, weight


def _matching_values(value, expected):
    candidate = np.asarray(value, dtype=np.float64)
    target = np.asarray(expected, dtype=np.float64)
    if (candidate.shape != target.shape or not candidate.size
            or not np.isfinite(candidate).all() or not np.isfinite(target).all()):
        raise ValueError('Expected matching finite shape or sensor arrays')
    return candidate, target


def portrait_style_step_loss(shape, wanted, capture, observation, *, replay_weight=.16):
    """Evaluate a real render against the shape and the observed quantizer bins."""
    actual, target = _matching_values(shape, wanted)
    before, _ = _matching_values(capture, observation)
    low, high, weight = _censored_sensor(observation, replay_weight)
    difference = before - np.clip(before, low, high)
    return float(np.square(actual - target).mean() + weight * np.square(difference).sum())


def predict_portrait_style_step(start_shape, moved_shape, wanted, start_capture, moved_capture,
                                observation, *, maximum, replay_weight=.16):
    """Minimize the convex loss of a local linear response, with zero and one available."""
    start, target = _matching_values(start_shape, wanted)
    moved, _ = _matching_values(moved_shape, wanted)
    sensor_start, _ = _matching_values(start_capture, observation)
    sensor_end, _ = _matching_values(moved_capture, observation)
    low, high, weight = _censored_sensor(observation, replay_weight)
    if not isinstance(maximum, Real) or not np.isfinite(maximum) or maximum < 1.:
        raise ValueError('Expected a finite maximum step of at least one')
    shape_delta = moved - start
    sensor_delta = sensor_end - sensor_start
    offset = float(np.mean((start - target) * shape_delta))
    curvature = float(np.square(shape_delta).mean())
    if curvature == 0. and (weight == 0. or not np.any(sensor_delta)):
        return 1.

    def slope(step):
        sensor = sensor_start + step * sensor_delta
        distance = sensor - np.clip(sensor, low, high)
        return offset + step * curvature + weight * float((distance * sensor_delta).sum())

    lower_slope, upper_slope = slope(0.), slope(maximum)
    if lower_slope == upper_slope == 0.:
        return 1.
    if lower_slope >= 0.:
        return 0.
    if upper_slope < 0.:
        return float(maximum)
    lower, upper = 0., float(maximum)
    for _ in range(36):
        middle = (lower + upper) * .5
        if slope(middle) < 0.:
            lower = middle
        else:
            upper = middle
    return (lower + upper) * .5

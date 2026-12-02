"""Monotone response curves and exact integer replay for block-mean captures."""

from bisect import bisect_right
from fractions import Fraction
from numbers import Rational

import numpy as np

from portrait_affine_camera import _measure
from portrait_preimage import BlockMeanCamera


INPUT_KNOTS = (0, 64, 128, 192, 255)


def _quantizer_cuts(values, samples, inverse):
    knots = tuple(values)
    if len(knots) != len(INPUT_KNOTS) or any(isinstance(v, bool) or not isinstance(v, Rational) for v in knots):
        raise ValueError('Each response needs five rational output knots')
    knots = tuple(Fraction(int(v.numerator), int(v.denominator)) for v in knots)
    if any(x >= y for x, y in zip(knots, knots[1:])):
        raise ValueError('Response knots must be strictly increasing')

    highest = 255 * samples
    cuts = [0]
    source, target = (INPUT_KNOTS, knots) if inverse else (knots, INPUT_KNOTS)
    for code in range(1, 256):
        edge = Fraction(2 * code - 1, 2)
        segment = max(0, min(bisect_right(source, edge) - 1, len(source) - 2))
        left, right = source[segment:segment + 2]
        start, end = target[segment:segment + 2]
        position = start + (edge - left) * (end - start) / (right - left)
        limit = position * samples
        cuts.append(min(highest + 1, max(0, -(-limit.numerator // limit.denominator))))
    cuts.append(highest + 1)
    return knots, np.array(cuts, dtype=np.int64)


class ChannelResponseCamera:
    """Apply a global rational response to each channel after block averaging."""

    def __init__(self, scale, curves, *, inverse=False):
        self._grid = BlockMeanCamera(scale)
        self.scale = self._grid.scale
        values = tuple(curves)
        if len(values) != 3:
            raise ValueError('Expected one response for each of three channels')
        self.inverse = inverse
        self.curves, cuts = zip(*(_quantizer_cuts(v, self.scale**2, inverse) for v in values), strict=True)
        self._cuts = np.stack(cuts)

    def forward(self, sharp):
        sums = self.blocks(sharp).sum(axis=1, dtype=np.int64).reshape(-1, 3)
        levels = np.column_stack([np.searchsorted(table[1:-1], sums[:, ch], side='right')
                                  for ch, table in enumerate(self._cuts)])
        return levels.astype(np.uint8).reshape(sharp.shape[0] // self.scale, sharp.shape[1] // self.scale, 3)

    def contains(self, observation, sharp):
        return np.array_equal(self.forward(sharp), observation)

    def bounds(self, observation):
        raw = np.asarray(observation)
        if raw.ndim != 3 or not raw.size or raw.shape[-1] != 3 or raw.dtype != np.uint8:
            raise ValueError('Expected a nonempty BGR8 observation')
        codes = raw.astype(np.int16)
        return self._cuts[np.arange(3), codes], self._cuts[np.arange(3), codes + 1] - 1

    def blocks(self, sharp):
        return self._grid.blocks(sharp)

    def image(self, blocks, observation_shape):
        return self._grid.image(blocks, observation_shape)

    def project_sum_intervals(self, proposal, lower, upper, *, preserve=None):
        return self._grid.project_sum_intervals(proposal, lower, upper, preserve=preserve)

    def project_smooth(self, observation, proposal, *, preserve=None):
        lower, upper = self.bounds(observation)
        return self._grid.project_smooth_sum_intervals(proposal, lower, upper, preserve=preserve)


def _project_parameters(parameters, lower, upper, final_minimum):
    clipped = np.clip(parameters, lower, upper)
    if clipped.sum() >= final_minimum:
        return clipped
    left, right = 0., float((upper - parameters).max())
    for _ in range(24):
        middle = (left + right) * .5
        if np.clip(parameters + middle, lower, upper).sum() < final_minimum:
            left = middle
        else:
            right = middle
    return np.clip(parameters + right, lower, upper)


def _fit_knots(raw, means, weights, supported, scale, gain, penalty):
    knots = np.array(INPUT_KNOTS, dtype=np.float64)
    widths = np.diff(knots)
    piece = np.clip((means[:, None] - knots[:-1]) / widths, 0., 1.)
    design = np.column_stack((np.ones(len(piece)), piece))
    # The ordering and slope bounds ensure every code between the supported endpoints is attainable.
    limit = min(.9 * scale**2, 2.2 * gain)
    lower = np.r_[-24., widths * .35 * gain]
    upper = np.r_[min(24., float(supported.min()) + .49), widths * limit]
    minimum = float(supported.max()) - .49
    if np.any(lower > upper) or upper.sum() < minimum:
        raise ValueError('The allowed response slopes cannot reproduce the observation range')
    prior = np.r_[0., widths * gain]
    regularisation = np.eye(len(knots)) * penalty
    # Keep adjacent segment slopes close while allowing a bounded tone bend.
    difference = np.diff(np.eye(len(widths)), axis=0) * (64. / widths)
    regularisation[1:, 1:] += .5 * penalty * (difference.T @ difference)
    curvature = (design.T * weights) @ design + regularisation
    step = 1. / np.linalg.eigvalsh(curvature)[-1]
    low_code = np.where(raw > 0, raw - .5, -np.inf)
    high_code = np.where(raw < 255, raw + .5, np.inf)
    current = ahead = _project_parameters(prior, lower, upper, minimum)
    for iteration in range(96):
        estimate = design @ ahead
        residual = estimate - np.clip(estimate, low_code, high_code)
        gradient = design.T @ (weights * residual) + regularisation @ (ahead - prior)
        next_point = _project_parameters(ahead - step * gradient, lower, upper, minimum)
        ahead = next_point + (iteration / (iteration + 3.)) * (next_point - current)
        current = next_point
    return tuple(Fraction(float(v)).limit_denominator(16384) for v in np.cumsum(current))


def _inverse_design(code):
    breaks = np.array(INPUT_KNOTS, dtype=np.float64)
    pieces = np.clip((code[:, None] - breaks[:-1]) / np.diff(breaks), 0., 1.)
    return np.column_stack((np.ones(len(pieces)), pieces))


def _project_inverse(parameters, low, high, limits):
    """Project onto the slope box and the sensor-range support halfspaces."""
    answer = parameters.copy()
    credit = np.zeros((len(limits) + 1, len(answer)))
    for _ in range(24):
        previous = answer
        shifted = answer + credit[0]
        answer = np.clip(shifted, low, high)
        credit[0] = shifted - answer
        for j, (normal, minimum) in enumerate(limits, 1):
            shifted = answer + credit[j]
            excess = max(0., minimum - normal @ shifted)
            answer = shifted + (excess / (normal @ normal)) * normal
            credit[j] = shifted - answer
        if np.max(np.abs(answer - previous)) < 1.e-7:
            break
    return answer


def _fit_inverse_knots(raw, means, weights, supported, scale, gain, penalty):
    widths = np.diff(INPUT_KNOTS)
    prior = np.r_[0., widths / gain]
    lower = np.r_[-24., widths * max(1. / (.9 * scale**2), 1. / (2.2 * gain))]
    upper = np.r_[24., widths / (.35 * gain)]
    limits = []
    if supported.min() < 255:
        limits.append((_inverse_design(np.array([float(supported.min()) + .5]))[0], .005))
    if supported.max() > 0:
        limits.append((-_inverse_design(np.array([float(supported.max()) - .5]))[0], -254.995))
    design_low = _inverse_design(raw - .5) * (raw > 0)[:, None]
    design_high = _inverse_design(raw + .5) * (raw < 255)[:, None]
    regularisation = np.eye(len(INPUT_KNOTS)) * penalty
    diff = np.diff(np.eye(len(widths)), axis=0) * (64. / widths)
    regularisation[1:, 1:] += .5 * penalty * (diff.T @ diff)
    curvature = (design_low.T * weights) @ design_low + (design_high.T * weights) @ design_high + regularisation
    step = 1. / np.linalg.eigvalsh(curvature)[-1]
    current = ahead = _project_inverse(prior, lower, upper, limits)
    for iteration in range(140):
        above = np.where(raw > 0, np.maximum(design_low @ ahead - means, 0.), 0.)
        below = np.where(raw < 255, np.minimum(design_high @ ahead - means, 0.), 0.)
        gradient = design_low.T @ (weights * above) + design_high.T @ (weights * below)
        gradient += regularisation @ (ahead - prior)
        next_point = _project_inverse(ahead - step * gradient, lower, upper, limits)
        ahead = next_point + (iteration / (iteration + 3.)) * (next_point - current)
        current = next_point
    if (np.any(current < lower - 1.e-4) or np.any(current > upper + 1.e-4)
            or any(normal @ current < minimum - 1.e-4 for normal, minimum in limits)):
        raise ArithmeticError('Inverse fit did not reach the supported slope and intensity region')
    return tuple(Fraction(float(v)).limit_denominator(16384) for v in np.cumsum(current))


def fit_response_camera(observation, means, weights, *, scale, initial_gain, shared, penalty=.04, inverse=False):
    """Fit a bounded tone curve with a shared or per-channel response from one pair.

    Zero-weight cells contribute no fit residual. Their observed codes remain
    attainable so the same fitted response can be checked on the full frame.
    The inverse fit measures residuals in the source's block-mean intensity units.
    """
    raw, source, mass = _measure(observation, means, weights)
    reference = BlockMeanCamera(scale, initial_gain)
    gain = float(reference.gain)
    if reference.scale < 2 or not 0 < gain <= .9 * scale**2 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError('Expected an attainable positive prior gain and a positive regularization')
    fit = _fit_inverse_knots if inverse else _fit_knots
    if shared:
        packed = np.broadcast_to(mass[..., None] / 3., raw.shape)
        curve = fit(raw.ravel(), source.ravel(), packed.ravel(), raw, scale, gain, penalty)
        curves = (curve,) * 3
    else:
        curves = tuple(fit(raw[..., ch].ravel(), source[..., ch].ravel(), mass.ravel(), raw[..., ch],
                           scale, gain, penalty) for ch in range(3))
    camera = ChannelResponseCamera(scale, curves, inverse=inverse)
    lower, upper = camera.bounds(raw)
    if np.any(lower > upper):
        raise ArithmeticError('Fitted response left an unattainable observation code')
    return camera

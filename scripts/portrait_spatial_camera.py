"""Exact block replay with a bounded spatial change to the midtone response."""

from fractions import Fraction

import numpy as np

from portrait_affine_camera import ChannelAffineCamera, _measure
from portrait_preimage import BlockMeanCamera


_NORMALIZATION = 254**2
_FIELD_STEPS = 8


class SpatialResponseCamera:
    """Shift each affine inverse cut towards lighter or darker source tones.

    The shift is an integer eighth of a source gray level at the midtone.
    Its quadratic envelope reaches zero at the first and last quantizer cuts.
    """

    def __init__(self, scale, gains, offsets, field):
        base = ChannelAffineCamera(scale, gains, offsets)
        self.scale = base.scale
        self._grid = BlockMeanCamera(self.scale)
        value = np.asarray(field)
        if (value.ndim != 3 or not value.size or value.shape[-1] != 3 or value.dtype.kind not in 'iu'
                or np.any(value < -2048) or np.any(value > 2048)):
            raise ValueError('Expected a nonempty integer field in bounded eighth-gray units')
        self.gains = base.gains
        self.offsets = base.offsets
        self.field = value.astype(np.int16)
        self.field.flags.writeable = False
        n = self.scale**2
        greatest_change = Fraction(4 * 253, _FIELD_STEPS * _NORMALIZATION)
        for gain, column in zip(self.gains, self.field.transpose(2, 0, 1), strict=True):
            # Each quantization bin must span at least one possible integer block sum.
            if 1 / gain - greatest_change * int(np.abs(column).max()) < Fraction(1, n):
                raise ValueError('The field is too strong for monotone integer quantization')

    def _cuts(self, levels):
        values = np.clip(levels.astype(np.int64), 1, 255)
        result = np.empty_like(values)
        n = self.scale**2
        limit = 255 * n + 1
        for ch, (gain, offset) in enumerate(zip(self.gains, self.offsets, strict=True)):
            code = values[..., ch]
            factor = gain.denominator * _FIELD_STEPS * _NORMALIZATION
            bend = 8 * gain.numerator
            denominator = 2 * gain.numerator * _FIELD_STEPS * _NORMALIZATION
            # The fast integer path covers ordinary camera gains. Python integers keep arbitrary rational gains exact.
            worst = n * ((509 + 2 * abs(offset)) * factor + _NORMALIZATION * 2048 * bend)
            if max(worst, denominator) > np.iinfo(np.int64).max:
                code = code.astype(object)
            weighted = (2 * code - 1 - 2 * offset) * factor
            weighted += (code - 1) * (255 - code) * self.field[..., ch] * bend
            result[..., ch] = np.clip(-((-n * weighted) // denominator), 0, limit)
        return result

    def bounds(self, observation):
        raw = np.asarray(observation)
        if raw.shape != self.field.shape or raw.dtype != np.uint8:
            raise ValueError('Observation must match the camera grid and have BGR8 pixels')
        lower = np.where(raw == 0, 0, self._cuts(raw))
        upper = np.where(raw == 255, 255 * self.scale**2, self._cuts(raw.astype(np.int16) + 1) - 1)
        return lower, upper

    def blocks(self, sharp):
        return self._grid.blocks(sharp)

    def forward(self, sharp):
        if np.shape(sharp) != (self.field.shape[0] * self.scale, self.field.shape[1] * self.scale, 3):
            raise ValueError('Image dimensions must match the spatial camera grid')
        sums = self.blocks(sharp).sum(axis=1, dtype=np.int64).reshape(self.field.shape)
        lower = np.zeros(self.field.shape, dtype=np.int16)
        upper = np.full(self.field.shape, 256, dtype=np.int16)
        for _ in range(8):
            middle = (lower + upper) // 2
            passes = sums >= self._cuts(middle)
            lower = np.where(passes, middle, lower)
            upper = np.where(passes, upper, middle)
        return lower.astype(np.uint8)

    def contains(self, observation, sharp):
        return np.array_equal(self.forward(sharp), observation)

    def project_smooth(self, observation, proposal, *, preserve=None):
        lower, upper = self.bounds(observation)
        return self._grid.project_smooth_sum_intervals(proposal, lower, upper, preserve=preserve)


def _basis(shape):
    h, w = shape
    x, y = np.meshgrid((2 * np.arange(w) + 1) / w - 1, (2 * np.arange(h) + 1) / h - 1)
    return np.stack((x, y, x * y, x**2 - 1 / 3, y**2 - 1 / 3), axis=-1)


def _unit_ball(values, budget):
    absolute = np.abs(values)
    if absolute.sum() <= budget:
        return values
    sorted_abs = np.sort(absolute)[::-1]
    level = (np.cumsum(sorted_abs) - budget) / np.arange(1, len(values) + 1)
    return np.sign(values) * np.maximum(absolute - level[sorted_abs > level][-1], 0.)


def _fit_field(low, high, lx, hx, means, weights, budget):
    penalty = .025
    curvature = (lx.T * weights) @ lx + (hx.T * weights) @ hx + penalty * np.eye(lx.shape[1])
    step = 1. / np.linalg.eigvalsh(curvature)[-1]
    current = ahead = np.zeros(lx.shape[1])
    for i in range(110):
        left = np.maximum(low + lx @ ahead - means, 0.)
        right = np.minimum(high + hx @ ahead - means, 0.)
        gradient = lx.T @ (weights * left) + hx.T @ (weights * right) + penalty * ahead
        new = _unit_ball(ahead - step * gradient, budget)
        ahead = new + (i / (i + 3.)) * (new - current)
        current = new
    return current


def fit_spatial_camera(observation, means, weights, base, *, shared):
    """Fit a bounded quadratic field to distances in source block-mean units."""
    raw, source, mass = _measure(observation, means, weights)
    start_lower, start_upper = base.bounds(raw)
    if np.any(start_lower > start_upper):
        raise ValueError('Base camera cannot reproduce the supplied observation range')
    definition = _basis(raw.shape[:2])
    low_code = raw.astype(np.float64) - .5
    high_code = low_code + 1.
    gain = np.array(base.gains, dtype=np.float64)
    offset = np.array(base.offsets, dtype=np.float64)
    lower = np.where(raw > 0, (low_code - offset) / gain, -np.inf)
    upper = np.where(raw < 255, (high_code - offset) / gain, np.inf)
    low_weight = np.where(raw > 0, 4 * (low_code - .5) * (254.5 - low_code) / _NORMALIZATION, 0.)
    high_weight = np.where(raw < 255, 4 * (high_code - .5) * (254.5 - high_code) / _NORMALIZATION, 0.)
    lhs = definition[..., None, :] * low_weight[..., None]
    rhs = definition[..., None, :] * high_weight[..., None]
    # The bound protects monotonicity at active clipping edges in every channel.
    budget = min(32., 0.75 * (1. / max(gain) - 1. / base.scale**2) * _NORMALIZATION / (4 * 253))
    if budget < .25:
        raise ValueError('Base gains leave too little room for a spatial response')
    if shared:
        count = definition.shape[-1]
        packed = np.broadcast_to(mass[..., None] / 3., raw.shape)
        fit = _fit_field(lower.ravel(), upper.ravel(), lhs.reshape(-1, count), rhs.reshape(-1, count),
                         source.ravel(), packed.ravel(), budget)
        coefficients = np.broadcast_to(fit[:, None], (len(fit), 3))
    else:
        count = definition.shape[-1]
        coefficients = np.column_stack([_fit_field(lower[..., c].ravel(), upper[..., c].ravel(),
                                                  lhs[..., c, :].reshape(-1, count), rhs[..., c, :].reshape(-1, count),
                                                  source[..., c].ravel(), mass.ravel(), budget) for c in range(3)])
    field = np.rint((definition @ coefficients) * _FIELD_STEPS).astype(np.int16)
    strong = SpatialResponseCamera(base.scale, base.gains, base.offsets, field)
    lo, hi = strong.bounds(raw)
    if np.all(lo <= hi):
        return strong

    # A held-out cell may fall near an affine clipping endpoint. A common
    # scale keeps the inferred field smooth while restoring bin support.
    best = SpatialResponseCamera(base.scale, base.gains, base.offsets, np.zeros_like(field))
    left, right = 0., 1.
    for _ in range(8):
        middle = (left + right) * .5
        partial = np.rint(field * middle).astype(np.int16)
        candidate = SpatialResponseCamera(base.scale, base.gains, base.offsets, partial)
        lo, hi = candidate.bounds(raw)
        if np.all(lo <= hi):
            best, left = candidate, middle
        else:
            right = middle
    return best

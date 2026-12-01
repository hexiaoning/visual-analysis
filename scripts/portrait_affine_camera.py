"""Fit bounded global photometry before projecting a portrait to its observation."""

from fractions import Fraction

import numpy as np

from portrait_preimage import BlockMeanCamera


class ChannelAffineCamera:
    """Three positive gain and integer pedestal pairs on one camera grid."""

    def __init__(self, scale, gains, offsets):
        self._channels = tuple(BlockMeanCamera(scale, gain, offset)
                               for gain, offset in zip(gains, offsets, strict=True))
        if len(self._channels) != 3 or any(camera.gain <= 0 for camera in self._channels):
            raise ValueError("Expected three positive gains and three integer offsets")
        self.scale = self._channels[0].scale
        self.gains = tuple(camera.gain for camera in self._channels)
        self.offsets = tuple(camera.offset for camera in self._channels)

    def forward(self, sharp):
        return np.stack([camera.forward(sharp)[..., c] for c, camera in enumerate(self._channels)], axis=-1)

    def project_smooth(self, observation, proposal):
        bounds = [camera.bounds(observation) for camera in self._channels]
        lower = np.stack([pair[0][..., c] for c, pair in enumerate(bounds)], axis=-1)
        upper = np.stack([pair[1][..., c] for c, pair in enumerate(bounds)], axis=-1)
        return self._channels[0].project_smooth_sum_intervals(proposal, lower, upper)


def _measure(observation, means, weights):
    raw = np.asarray(observation)
    source = np.asarray(means, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if (raw.ndim != 3 or raw.shape[-1] != 3 or not raw.size or raw.dtype != np.uint8
            or source.shape != raw.shape or not np.isfinite(source).all() or np.any((source < 0) | (source > 255))
            or mass.shape != raw.shape[:2] or not np.isfinite(mass).all() or np.any(mass < 0)
            or not np.isfinite(mass.sum()) or mass.sum() <= 0):
        raise ValueError("Expected RGB8 observations, source block means, and nonnegative spatial weights")
    return raw, source, mass / mass.sum()


def _fit_one(raw, source, mass, gain, offset, scale, *, gain_ratio, offset_radius):
    q = raw.ravel()[None, :].astype(np.float64)
    source = source.ravel()[None, :]
    mass = mass.ravel()[None, :]
    offsets = np.arange(offset - offset_radius, offset + offset_radius + 1)
    offsets = offsets[offsets <= int(q.min())]
    max_gain = min(float(scale**2), float(gain) * gain_ratio)
    min_gain = np.maximum(float(gain) / gain_ratio, (float(q.max()) - .5 - offsets) / 255.)
    valid = min_gain <= max_gain
    offsets, min_gain = offsets[valid], min_gain[valid]
    if not len(offsets):
        raise ValueError("The prescribed camera range cannot reproduce these observation levels")

    lower_cut = q - offsets[:, None] - .5
    upper_cut = q - offsets[:, None] + .5
    has_lower = q > 0
    has_upper = q < 255
    prior = 1. / float(gain)
    left = np.full((len(offsets), 1), 1. / max_gain)
    right = (1. / min_gain)[:, None]
    # Inverse slope maps every finite quantizer edge linearly into source-gray
    # units. Distance to these intervals is convex for a fixed pedestal.
    regularization = 64. / prior**2
    for _ in range(24):
        mid = .5 * (left + right)
        too_high = np.where(has_upper, np.minimum(mid * upper_cut - source, 0.), 0.)
        too_low = np.where(has_lower, np.maximum(mid * lower_cut - source, 0.), 0.)
        derivative = ((too_high * upper_cut + too_low * lower_cut) * mass).sum(axis=1, keepdims=True)
        derivative += (mid - prior) * regularization
        left = np.where(derivative < 0, mid, left)
        right = np.where(derivative >= 0, mid, right)
    slope = .5 * (left + right)
    over = np.where(has_upper, np.minimum(slope * upper_cut - source, 0.), 0.)
    under = np.where(has_lower, np.maximum(slope * lower_cut - source, 0.), 0.)
    loss = ((over**2 + under**2) * mass).sum(axis=1)
    loss += regularization * (slope[:, 0] - prior)**2 + .10 * (offsets - offset)**2
    take = int(np.argmin(loss))
    pedestal = int(offsets[take])
    minimum_exact = Fraction(max(0, 2 * int(q.max()) - 1 - 2 * pedestal), 510)
    inverse = Fraction(1. / slope[take, 0])
    rational = inverse.limit_denominator(1_000_000) or inverse
    selected = min(Fraction(scale**2), max(minimum_exact, rational))
    return selected, pedestal


def fit_photometric_cameras(observation, means, weights, *, scale, initial_gain):
    """Fit nested shared and per-channel cameras from one observation and proposal.

    Every observation level remains attainable on the declared RGB8 grid.
    The shared model allows moderate exposure and black-level changes. The
    channel model also permits a smaller deviation from the shared fit.
    """
    raw, source, mass = _measure(observation, means, weights)
    anchor = BlockMeanCamera(scale, initial_gain)
    if anchor.scale < 2 or not 0 < anchor.gain <= anchor.scale**2:
        raise ValueError("Expected a positive attainable gain on a block grid of at least two pixels")
    shared_gain, shared_offset = _fit_one(raw, source, np.broadcast_to(mass[..., None] / 3., raw.shape),
                                          anchor.gain, 0, scale, gain_ratio=1.25, offset_radius=16)
    shared = ChannelAffineCamera(scale, (shared_gain,)*3, (shared_offset,)*3)
    adjustments = [_fit_one(raw[..., c], source[..., c], mass, shared_gain, shared_offset,
                            scale, gain_ratio=1.16, offset_radius=8) for c in range(3)]
    gains, offsets = zip(*adjustments, strict=True)
    return shared, ChannelAffineCamera(scale, gains, offsets)


def inverse_replay_rms(observation, means, weights, camera):
    """Measure the minimum change in source block means implied by a camera."""
    raw, source, mass = _measure(observation, means, weights)
    gain = np.array(camera.gains, dtype=np.float64)
    offset = np.array(camera.offsets, dtype=np.float64)
    low = np.where(raw > 0, (raw - .5 - offset) / gain, -np.inf)
    high = np.where(raw < 255, (raw + .5 - offset) / gain, np.inf)
    correction = source - np.clip(source, low, high)
    return float(np.sqrt((np.square(correction).mean(axis=2) * mass).sum()))

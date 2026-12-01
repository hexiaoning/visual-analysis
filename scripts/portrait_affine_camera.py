"""Fit bounded global photometry before projecting a portrait to its observation."""

from fractions import Fraction
from numbers import Integral, Rational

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

    def contains(self, observation, sharp):
        return np.array_equal(self.forward(sharp), observation)

    def bounds(self, observation):
        bounds = [camera.bounds(observation) for camera in self._channels]
        lower = np.stack([pair[0][..., c] for c, pair in enumerate(bounds)], axis=-1)
        upper = np.stack([pair[1][..., c] for c, pair in enumerate(bounds)], axis=-1)
        return lower, upper

    def blocks(self, sharp):
        return self._channels[0].blocks(sharp)

    def image(self, blocks, observation_shape):
        return self._channels[0].image(blocks, observation_shape)

    def project_sum_intervals(self, proposal, lower, upper, *, preserve=None):
        return self._channels[0].project_sum_intervals(proposal, lower, upper, preserve=preserve)

    def project_smooth(self, observation, proposal, *, preserve=None):
        lower, upper = self.bounds(observation)
        return self._channels[0].project_smooth_sum_intervals(proposal, lower, upper, preserve=preserve)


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

def _protected_channel_options(raw, proposal, mask, base, channel, fixed, total, counts, gain_ratio, offset_radius):
    # The existing interval routine intersects exactly these quantized constraints.
    # Repeat one channel to apply it independently of the other two channels.
    observed = np.repeat(raw[..., channel:channel+1], 3, axis=2)
    image = np.repeat(proposal[..., channel:channel+1], 3, axis=2)
    options = {(base.gain, base.offset)}
    for offset in range(base.offset-offset_radius, base.offset+offset_radius+1):
        sensor = BlockMeanCamera(base.scale, base.gain, offset)
        interval = sensor.protected_low_gain_interval(observed, image, mask)
        if interval is None:
            continue
        left = max(interval[0], base.gain/gain_ratio)
        right = min(interval[1], base.gain*gain_ratio)
        if left < right:
            options.update((left+(right-left)*Fraction(k, 6), offset) for k in range(6))
        # The user gain cap is inclusive, the quantization interval is half-open.
        if left <= right < interval[1]:
            options.add((right, offset))

    chosen, lows, highs, penalties = [], [], [], []
    distance = np.maximum(1, counts)
    for gain, offset in sorted(options):
        lower, upper = BlockMeanCamera(base.scale, gain, offset).bounds(observed)
        lo = np.maximum(lower[..., 0].ravel(), fixed)
        hi = np.minimum(upper[..., 0].ravel(), fixed+255*counts)
        if np.any(lo > hi):
            continue
        chosen.append((gain, offset))
        lows.append((lo-total)/distance)
        highs.append((hi-total)/distance)
        penalties.append(64.*float(gain/base.gain-1)**2 + .1*(offset-base.offset)**2)
    return chosen, np.stack(lows), np.stack(highs), np.array(penalties)


def _colour_pair_loss(first, second, mass):
    """Squared separation between feasible channel offsets in each block."""
    low, high = first
    other_low, other_high = second
    loss = np.empty((len(low), len(other_low)))
    for i, (left, right) in enumerate(zip(low, high, strict=True)):
        gap = np.maximum(0., np.maximum(left-other_high, other_low-right))
        loss[i] = (np.square(gap)*mass).sum(axis=1)
    return loss


def fit_protected_colour_camera(camera, observation, draft, preserve, weights, *,
                                gain_ratio=Fraction(6, 5), offset_radius=8):
    """Choose per-channel gain and offset from a bounded, replay-feasible grid.

    The starting scalar camera must allow replay with the requested pixels
    held at their draft values. The fit jointly penalizes intensity changes
    and the minimum separations between channel corrections. It optimizes the
    discrete camera grid exactly and always includes the starting camera.
    """
    image = np.asarray(draft)
    mask = np.asarray(preserve)
    side = camera.scale
    raw = np.asarray(observation)
    if (isinstance(gain_ratio, (bool, np.bool_)) or not isinstance(gain_ratio, Rational) or gain_ratio < 1
            or isinstance(offset_radius, (bool, np.bool_)) or not isinstance(offset_radius, Integral)
            or offset_radius < 0):
        raise ValueError("Expected an exact gain ratio of at least one and a nonnegative integer offset radius")
    gain_ratio = Fraction(gain_ratio)
    if (raw.ndim != 3 or raw.shape[-1] != 3 or not raw.size
            or image.shape != (raw.shape[0]*side, raw.shape[1]*side, 3)
            or image.dtype != np.uint8 or mask.dtype != np.bool_ or mask.shape != image.shape[:2]
            or not 0 < camera.gain < side**2):
        raise ValueError("Expected matching RGB8 block images, a boolean mask and a positive low gain")
    pixels = camera.blocks(image)
    totals = pixels.sum(axis=1, dtype=np.int64).reshape(raw.shape)
    raw, _, mass = _measure(raw, totals/side**2, weights)
    lower, upper = camera.bounds(raw)
    height, width = raw.shape[:2]
    locked = mask.reshape(height, side, width, side).transpose(0, 2, 1, 3).reshape(-1, side**2)
    fixed = np.sum(pixels.reshape(-1, 3, side**2), where=locked[:, None, :], axis=2, dtype=np.int64)
    counts = side**2-locked.sum(axis=1)
    if np.any((upper.reshape(-1, 3) < fixed) | (lower.reshape(-1, 3) > fixed+255*counts[:, None])
              | (lower > upper).reshape(-1, 3)):
        raise ValueError("The starting camera cannot reproduce the observation with the requested protection")
    candidates = [_protected_channel_options(raw, image, mask, camera, c, fixed[:, c],
                                             totals[..., c].ravel(), counts, gain_ratio, offset_radius)
                  for c in range(3)]
    mass = mass.ravel()*counts/side**2
    means, separations = [], []
    for _, lo, hi, penalty in candidates:
        edits = np.maximum(lo, 0.)+np.minimum(hi, 0.)
        means.append(np.square(edits)@mass + penalty)
        separations.append((lo, hi))

    b, g, r = means
    bg = _colour_pair_loss(separations[0], separations[1], mass)
    br = _colour_pair_loss(separations[0], separations[2], mass)
    gr = _colour_pair_loss(separations[1], separations[2], mass)
    rest = g[:, None]+r[None, :]+2.*gr
    best = np.inf
    indices = (0, 0, 0)
    for first, intensity in enumerate(b):
        loss = intensity+rest+2.*(bg[first, :, None]+br[first, None, :])
        position = int(np.argmin(loss))
        if loss.flat[position] < best:
            best = loss.flat[position]
            indices = (first, *np.unravel_index(position, loss.shape))
    gains, offsets = zip(*(values[0][i] for values, i in zip(candidates, indices, strict=True)), strict=True)
    return ChannelAffineCamera(side, gains, offsets)

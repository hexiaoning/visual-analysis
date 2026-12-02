"""Smooth replay-induced color while preserving brightness and camera sums."""

from numbers import Integral

import numpy as np

from portrait_neutral_preimage import _balance_rows, _tiles


_OPPONENTS = ((1, 0, -1), (1, -1, 1))


def _zero_sum_offsets(proposal, lower, upper, compliance):
    """Project each block onto its pixel bounds and zero-sum constraint."""
    low_shift = ((lower - proposal) / compliance).min(axis=1)
    high_shift = ((upper - proposal) / compliance).max(axis=1)
    for _ in range(20):
        shift = (low_shift + high_shift) * .5
        probe = np.clip(proposal + shift[:, None] * compliance, lower, upper)
        too_bright = probe.sum(axis=1, dtype=np.float64) > 0
        high_shift = np.where(too_bright, shift, high_shift)
        low_shift = np.where(too_bright, low_shift, shift)
    proposal = np.clip(np.rint(proposal + ((low_shift + high_shift) * .5)[:, None] * compliance),
                       lower, upper).astype(np.int16)
    return _balance_rows(proposal, lower, upper, np.zeros(len(proposal), dtype=np.int64))


def _soften_grid(correction, side, sigma):
    """Spread chromatic jumps across each grid line with a tapered profile."""
    offsets = np.zeros_like(correction)
    radius = min(side // 2, max(1, int(np.ceil(min(side, 2. * sigma)))))
    for source, target in ((correction, offsets), (correction.T, offsets.T)):
        cuts = np.arange(side, source.shape[1], side)
        jump = source[:, cuts] - source[:, cuts - 1]
        for distance in range(radius):
            weight = .40 * np.exp(-.5*(distance/sigma)**2) * np.cos(.5*np.pi*distance/radius)**2
            shift = np.float32(weight) * jump
            target[:, cuts - 1 - distance] += shift
            target[:, cuts + distance] -= shift
    return offsets


def _edge_energy(correction, side):
    boundary = 0.
    overall = 0.
    for source in (correction, correction.T):
        edge = np.square(np.diff(source, axis=1))
        if edge.size:
            overall += float(edge.mean())
        seams = edge[:, side - 1::side]
        if seams.size:
            boundary += float(seams.mean())
    return boundary + .25 * overall


def smooth_opponent_preimage(camera, observation, guide, anchor, *, sigma, passes=1):
    """Smooth color correction from a guide, holding B + 2G + R and all block sums.

    Both color directions have zero dot product with (1, 2, 1). Their
    integer coefficients sum to zero in every camera block so the result
    replays under the anchor's camera. The guide supplies the texture
    reference used to measure the correction along the camera grid.
    """
    source, exact = np.asarray(guide), np.asarray(anchor)
    if (source.dtype != np.uint8 or exact.dtype != np.uint8 or source.shape != exact.shape
            or not np.isfinite(sigma) or sigma <= 0 or isinstance(passes, (bool, np.bool_))
            or not isinstance(passes, Integral) or passes < 1
            or not camera.contains(observation, exact)):
        raise ValueError('Expected matching BGR8 rasters, an exact anchor and positive smoothing parameters')

    side = camera.scale
    if side == 1:
        return exact.copy()
    h, w = exact.shape[:2]
    current = exact.astype(np.int16)
    source = source.astype(np.int16)
    distance = np.minimum(np.arange(side), np.arange(side)[::-1])
    depth = np.minimum(distance[:, None], distance[None, :]).astype(np.float32)
    compliance = (.04 + .96 * depth / max(float(depth.max()), 1.)).reshape(-1)
    for _ in range(passes):
        for direction in _OPPONENTS:
            axis = np.array(direction, dtype=np.int16)
            correction = ((current - source) @ axis).astype(np.float32) / float(axis @ axis)
            offsets = _soften_grid(correction, side, sigma)
            # Positive and negative coefficients exchange capacity constraints.
            active = axis != 0
            pixels, signs = current[..., active], axis[active]
            lower = np.max(np.where(signs > 0, -pixels, pixels - 255), axis=-1)
            upper = np.min(np.where(signs > 0, 255 - pixels, pixels), axis=-1)
            projected = _zero_sum_offsets(_tiles(offsets, side), _tiles(lower, side), _tiles(upper, side),
                                          compliance)
            field = projected.reshape(h//side, w//side, side, side).transpose(0, 2, 1, 3).reshape(h, w)
            if _edge_energy(correction + field, side) < _edge_energy(correction, side):
                current += field[..., None] * axis
    return current.astype(np.uint8)

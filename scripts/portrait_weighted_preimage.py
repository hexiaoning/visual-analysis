"""Move perceptually costly corrections within already valid camera block sums."""

from numbers import Integral

import cv2
import numpy as np


def _rows(image, side):
    height, width, channels = image.shape
    return image.reshape(height//side, side, width//side, side, channels).transpose(
        0, 2, 4, 1, 3).reshape(-1, side**2)


def minimum_region_change(camera, observation, proposal, region, *, fixed=None):
    """Return a rigorous RGB RMS lower bound for editing a boolean region."""
    proposal = np.asarray(proposal)
    pixels = camera.blocks(proposal)
    mask = np.asarray(region)
    if mask.shape != proposal.shape[:2] or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty boolean region matching the proposal")
    inside = _rows(mask[..., None], camera.scale)
    n = inside.sum(axis=1, dtype=np.int64).repeat(3)
    source = np.sum(pixels, where=np.repeat(inside, 3, axis=0), axis=1, dtype=np.int64)
    lo, hi = camera.bounds(observation)
    height, width = proposal.shape[:2]
    shape = (height//camera.scale, width//camera.scale, 3)
    if lo.shape != shape or np.any(lo > hi):
        raise ValueError("Expected feasible observations matching the block layout")
    if fixed is not None:
        fixed = np.asarray(fixed)
        if fixed.shape != proposal.shape or not camera.contains(observation, fixed):
            raise ValueError("Expected fixed block sums from a valid preimage")
        lo = hi = camera.blocks(fixed).sum(axis=1, dtype=np.int64)
    low = np.maximum(0, lo.ravel() - 255*(pixels.shape[1]-n))
    high = np.minimum(255*n, hi.ravel())
    amount = source - np.clip(source, low, high)
    return float(np.sqrt((np.square(amount.astype(np.float64)) / np.maximum(n, 1)).sum() / n.sum()))


def _project_rows(values, total):
    width = values.shape[1]
    allocated = values + ((total - values.sum(axis=1, dtype=np.float64))/width).astype(np.float32)[:, None]
    active = np.flatnonzero((allocated.min(axis=1) < 0.) | (allocated.max(axis=1) > 255.))
    if not len(active):
        return allocated
    # Correct clipped rows with a scalar multiplier. The inactive rows
    # already have the solution with every pixel free.
    solid = (total[active] == 0) | (total[active] == 255*width)
    allocated[active[solid]] = (total[active[solid]] // width)[:, None]
    active = active[~solid]
    if not len(active):
        return allocated
    x = values[active]
    wanted = total[active]
    average = wanted / width
    left = average - x.max(axis=1)
    right = average - x.min(axis=1)
    shift = (wanted - x.sum(axis=1, dtype=np.float64)) / width
    for _ in range(24):
        trial = x + shift.astype(np.float32)[:, None]
        current = np.clip(trial, 0., 255.)
        error = wanted - current.sum(axis=1, dtype=np.float64)
        done = np.abs(error) <= 2.e-5 * width
        if done.all():
            break
        left = np.where((error > 0) & ~done, shift, left)
        right = np.where((error < 0) & ~done, shift, right)
        free = ((trial > 0.) & (trial < 255.)).sum(axis=1)
        newton = shift + error / np.maximum(free, 1)
        reliable = (free > 0) & (newton > left) & (newton < right)
        shift = np.where(done, shift, np.where(reliable, newton, (left+right)*.5))
    allocated[active] = current
    return allocated


def _integer_rows(values, total):
    floor = np.floor(values).astype(np.int16)
    remaining = total-floor.sum(axis=1, dtype=np.int64)
    available = floor < 255
    remainder = np.where(available, values-floor, -np.inf)
    order = np.argsort(-remainder, axis=1, kind='stable')
    count = np.minimum(remaining, available.sum(axis=1))
    up = np.arange(values.shape[1])[None, :] < count[:, None]
    np.put_along_axis(floor, order, np.take_along_axis(floor, order, axis=1)+up, axis=1)
    return floor


def _energy(delta, weight, color, smoothness, transition=None):
    hue = delta - delta.mean(axis=2, keepdims=True)
    horizontal, vertical = np.diff(delta, axis=1), np.diff(delta, axis=0)
    energy = ((weight*np.square(delta)).sum(dtype=np.float64)
            + (color*np.square(hue)).sum(dtype=np.float64)
            + smoothness*(np.square(horizontal).sum(dtype=np.float64) + np.square(vertical).sum(dtype=np.float64)))
    if transition is not None:
        wx, wy = transition
        energy += (wx*np.square(horizontal)).sum(dtype=np.float64) + (wy*np.square(vertical)).sum(dtype=np.float64)
    return energy


def project_weighted_preimage(camera, proposal, matched, mask, *, weight, chroma, smoothness, iterations=36,
                              transition_weight=0.):
    """Optimize smooth corrections while using the same exact sums as matched.

    Larger mask values penalize both pixel changes and changes in color
    differences. The projected iterations keep the observed sums and RGB
    limits up to numerical tolerance. Balanced rounding restores integer sums.
    Transition weighting further smooths correction near the feathered boundary.
    """
    base = np.asarray(proposal)
    start = np.asarray(matched)
    attention = np.asarray(mask, dtype=np.float32)
    if (base.shape != start.shape or attention.shape != base.shape[:2]
            or not np.isfinite(attention).all() or np.any((attention < 0.) | (attention > 1.))
            or not all(np.isfinite(x) and 0. <= x <= 1000. for x in (weight, chroma, smoothness, transition_weight))
            or isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Integral) or iterations < 1):
        raise ValueError("Expected matching images and a unit mask with nonnegative bounded penalties")
    side = camera.scale
    camera.blocks(base)
    total = camera.blocks(start).sum(axis=1, dtype=np.int64)
    height, width = base.shape[:2]
    obs_shape = (height//side, width//side, 3)
    source = base.astype(np.float32)
    current = start.astype(np.float32)
    extrapolated = current
    w = 1. + weight * attention[..., None]
    c = chroma * attention[..., None]
    step = np.float32(1. / (1. + weight + chroma + 8.*(smoothness+transition_weight)))
    transition = None
    if transition_weight:
        halo = (4.*transition_weight*attention*(1.-attention))[..., None]
        transition = np.maximum(halo[:, 1:], halo[:, :-1]), np.maximum(halo[1:], halo[:-1])
    stencil = np.array([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]], np.float32)
    for i in range(iterations):
        offset = extrapolated - source
        laplace = cv2.filter2D(offset, -1, stencil, borderType=cv2.BORDER_REPLICATE)
        gradient = w*offset + c*(offset-offset.mean(axis=2, keepdims=True)) + smoothness*laplace
        if transition is not None:
            wx, wy = transition
            dx, dy = wx*np.diff(offset, axis=1), wy*np.diff(offset, axis=0)
            gradient[:, 1:] += dx
            gradient[:, :-1] -= dx
            gradient[1:] += dy
            gradient[:-1] -= dy
        updated = _project_rows(_rows(extrapolated-step*gradient, side), total)
        new = updated.reshape(*obs_shape, side, side).transpose(0, 3, 1, 4, 2).reshape(base.shape)
        extrapolated = new + (i/(i+3.))*(new-current)
        current = new
    rows = np.clip(_rows(current, side), 0., 255.)
    rounded = _integer_rows(rows, total)
    result = camera.image(rounded, obs_shape)
    if not np.array_equal(camera.blocks(result).sum(axis=1, dtype=np.int64), total):
        result = camera.project_matching_sums(result, start)
    if (_energy(result.astype(np.float32)-source, w, c, smoothness, transition)
            < _energy(start-source, w, c, smoothness, transition)):
        return result
    return start.copy()

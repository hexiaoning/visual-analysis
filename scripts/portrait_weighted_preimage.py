"""Move perceptually costly corrections within already valid camera block sums."""

from numbers import Integral

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


_LUMA = np.array([.114, .587, .299], np.float32)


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


def _structure_terms(source):
    luminance = source @ _LUMA
    terms = []
    for axis in (1, 0):
        detail = np.diff(luminance, axis=axis)
        strength = np.abs(detail)
        smooth = .20 + .80 * np.exp(-.5 * np.square(strength / 14.))
        sign = np.where(strength >= 6., np.sign(detail), 0.)
        # A surviving edge can change in magnitude without incurring a loss.
        room = np.where(sign != 0., strength * .25, 0.)
        terms.append((smooth[..., None], sign, room))
    return terms


def _contrast_deficit(change, sign, room):
    return np.minimum(0., (change @ _LUMA) * sign + room)


def _structure_gradient(delta, terms, smoothness, contrast_weight):
    horizontal, vertical = np.diff(delta, axis=1), np.diff(delta, axis=0)
    weighted = []
    for change, (smooth, sign, room) in zip((horizontal, vertical), terms, strict=True):
        update = smoothness * smooth * change
        if contrast_weight:
            gap = _contrast_deficit(change, sign, room)
            update += (contrast_weight * gap * sign)[..., None] * _LUMA
        weighted.append(update)
    dx, dy = weighted
    gradient = delta.copy()
    gradient[:, 1:] += dx
    gradient[:, :-1] -= dx
    gradient[1:] += dy
    gradient[:-1] -= dy
    return gradient


def _structure_energy(delta, terms, smoothness, contrast_weight):
    energy = np.square(delta).sum(dtype=np.float64)
    for axis, (smooth, sign, room) in zip((1, 0), terms, strict=True):
        change = np.diff(delta, axis=axis)
        energy += smoothness * (smooth * np.square(change)).sum(dtype=np.float64)
        if contrast_weight:
            energy += contrast_weight * np.square(_contrast_deficit(change, sign, room)).sum(dtype=np.float64)
    return energy


def project_structural_preimage(camera, observation, proposal, *, initial=None, smoothness=12.,
                                contrast_weight=24., boundary_smoothness=None, iterations=36, device="auto"):
    """Minimize correction texture and contrast loss within all valid sum bins.

    Flat areas of the proposal penalize rapidly changing corrections. A
    one-sided luminance term protects the sign and part of the amplitude of
    reliable draft edges. The continuous iterations can choose any mean in
    each camera bin. Final integer totals are enforced independently.
    Boundary smoothness can set the penalty across sensor tile boundaries.
    The automatic device uses a compatible GPU for portrait-size iterations.
    """
    base = np.asarray(proposal)
    init = None if initial is None else np.asarray(initial)
    lower, upper = camera.bounds(observation)
    totals = camera.blocks(base).sum(axis=1, dtype=np.int64)
    shape = (base.shape[0]//camera.scale, base.shape[1]//camera.scale, 3)
    if (lower.shape != shape or np.any(lower > upper)
            or not all(np.isfinite(v) and 0. <= v <= 1000. for v in (smoothness, contrast_weight))
            or (boundary_smoothness is not None
                and (not np.isfinite(boundary_smoothness) or not 0. <= boundary_smoothness <= 1000.))
            or isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Integral) or iterations < 1
            or device not in ("auto", "cpu", "gpu")
            or (init is not None and (init.shape != base.shape or not camera.contains(observation, init)))):
        raise ValueError("Expected feasible camera bins, valid initial image, bounded weights and a valid device")
    low, high = lower.ravel(), upper.ravel()
    if np.all((totals >= low) & (totals <= high)):
        return base.copy()
    seed = camera.project_smooth(observation, base) if init is None else init
    source = base.astype(np.float32)
    terms = _structure_terms(source)
    side = camera.scale
    if boundary_smoothness is not None:
        # Normalize all edge coefficients for the projected-gradient step bound.
        maximum = max(1., smoothness, boundary_smoothness)
        for axis, (weight, _, _) in zip((1, 0), terms, strict=True):
            weight *= smoothness / maximum
            border = [slice(None)] * weight.ndim
            border[axis] = slice(side-1, None, side)
            weight[tuple(border)] = boundary_smoothness / maximum
        smoothness = maximum
    accelerated = None
    if device == "gpu" or (device == "auto" and min(source.shape[:2]) >= 256 and iterations >= 12):
        try:
            from portrait_structural_gpu import StructuralGpuGradient
            accelerated = StructuralGpuGradient(source.shape, terms, smoothness, contrast_weight)
        except (ImportError, RuntimeError, TypeError, AttributeError):
            if device == "gpu":
                raise
    step = np.float32(1. / (1. + 8. * smoothness + 8. * contrast_weight * float(_LUMA @ _LUMA)))
    current = seed.astype(np.float32)
    extrapolated = current
    for i in range(iterations):
        offset = extrapolated-source
        if accelerated is not None:
            try:
                gradient = accelerated(offset)
            except RuntimeError:
                if device == "gpu":
                    raise
                accelerated = None
        if accelerated is None:
            gradient = _structure_gradient(offset, terms, smoothness, contrast_weight)
        stepped = _rows(extrapolated-step*gradient, side)
        updated = np.clip(stepped, 0., 255.)
        sums = updated.sum(axis=1, dtype=np.float64)
        target = np.clip(sums, low, high)
        repair = sums != target
        if repair.any():
            updated[repair] = _project_rows(stepped[repair], target[repair])
        new = updated.reshape(*shape, side, side).transpose(0, 3, 1, 4, 2).reshape(base.shape)
        extrapolated = new + (i/(i+3.))*(new-current)
        current = new

    continuous = np.clip(_rows(current, side), 0., 255.)
    integers = np.clip(np.rint(continuous.sum(axis=1, dtype=np.float64)).astype(np.int64), low, high)
    result = camera.image(_integer_rows(continuous, integers), shape)
    if not camera.contains(observation, result):
        result = BlockMeanCamera(side).project_sum_intervals(result, lower, upper)
    if (_structure_energy(result.astype(np.float32)-source, terms, smoothness, contrast_weight)
            < _structure_energy(seed-source, terms, smoothness, contrast_weight)):
        return result
    return seed.copy()

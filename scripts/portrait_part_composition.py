"""Compose disjoint local portrait edits while retaining exact sensor sums."""

from collections import deque
from heapq import heappop, heappush, merge
from itertools import combinations, product
from numbers import Integral
import math

import cv2
import numpy as np

from portrait_replay_feedback import remap_compensation
from portrait_thumbnail_registration import warp_local


def disjoint_part_masks(masks, feather=8.):
    """Assign overlapping pixels to one part and taper inside each boundary."""
    masks = np.asarray(masks, dtype=np.float32)
    if (masks.ndim != 3 or not masks.size or not np.isfinite(masks).all()
            or masks.min() < 0 or masks.max() > 1 or not np.isfinite(feather) or feather <= 0):
        raise ValueError("Expected a stack of spatial weights in [0, 1] and a positive feather distance")
    owner = np.argmax(masks, axis=0)
    disjoint = np.empty_like(masks)
    for index, mask in enumerate(masks):
        support = ((owner == index) & (mask > 0)).astype(np.uint8)
        distance = cv2.distanceTransform(np.pad(support, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        ramp = np.minimum(1., distance / feather)
        disjoint[index] = mask * ramp * ramp * (3. - 2. * ramp)
    return disjoint


def apply_part_texture(camera, anchor, donor, mask, *, sigma):
    """Transfer signed color texture and independently lock this part's block sums."""
    return apply_layered_texture(camera, anchor, ((donor, mask),), sigma=sigma)


def apply_layered_texture(camera, anchor, layers, *, sigma, maximum_change=None):
    """Combine high-frequency detail from several sources with one integer repair."""
    anchor = np.asarray(anchor)
    if anchor.ndim != 3 or anchor.shape[2] != 3 or not anchor.size or anchor.dtype != np.uint8:
        raise ValueError("Expected a BGR8 anchor portrait")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a positive finite texture scale")
    weight = np.zeros(anchor.shape[:2], np.float32)
    composite = np.zeros(anchor.shape, np.float32)
    for donor, mask in layers:
        donor = np.asarray(donor)
        mask = np.asarray(mask, dtype=np.float32)
        if donor.shape != anchor.shape or donor.dtype != np.uint8:
            raise ValueError("Expected matching BGR8 portraits")
        if mask.shape != weight.shape or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            raise ValueError("Expected one spatial weight in [0, 1] per pixel")
        weight += mask
        if np.any(weight > 1 + 1.e-6):
            raise ValueError("Layer weights must sum to at most one per pixel")
        delta = donor.astype(np.float32) - anchor
        band = delta - cv2.GaussianBlur(delta, (0, 0), sigma)
        composite += band * mask[..., None]
    proposed = np.clip(np.floor(anchor + composite + .5), 0, 255).astype(np.uint8)
    corrected = camera.project_matching_sums(proposed, anchor, preserve=weight == 0)
    if maximum_change is not None:
        return limit_texture_change(camera, anchor, corrected, maximum_change)
    return corrected


def transfer_texture_bands(camera, anchor, aligned, mask, *, include_amplitude=True, smooth=False):
    """Compare signed detail with equal-energy contrast changes at fixed sensor sums.

    Smooth repair distributes corrections across adjacent blocks before exact
    integer projection, reducing boundaries left by per-block adjustment.
    """
    anchor, aligned = np.asarray(anchor), np.asarray(aligned)
    weight = np.asarray(mask, dtype=np.float32)
    if (anchor.ndim != 3 or anchor.shape[-1] != 3 or not anchor.size
            or aligned.shape != anchor.shape or aligned.dtype != np.uint8 or anchor.dtype != np.uint8
            or weight.shape != anchor.shape[:2] or not np.isfinite(weight).all()
            or weight.min() < 0 or weight.max() > 1):
        raise ValueError("Expected aligned BGR8 portraits and a unit spatial mask")

    original = current = anchor.astype(np.float32)
    donor = source = aligned.astype(np.float32)
    signed = np.zeros_like(current)
    amplitude = np.zeros_like(current) if include_amplitude else None
    for blur, support, contribution in ((1., 4., 1.), (3.2, 9., 1.), (10., 21., .8)):
        current_low = cv2.GaussianBlur(original, (0, 0), blur)
        source_low = cv2.GaussianBlur(donor, (0, 0), blur)
        current_detail, source_detail = current - current_low, source - source_low
        signed += contribution * (source_detail - current_detail)
        if amplitude is not None:
            current_power = cv2.GaussianBlur(np.square(current_detail), (0, 0), support)
            source_power = cv2.GaussianBlur(np.square(source_detail), (0, 0), support)
            ratio = np.clip(np.sqrt((source_power + 4.) / (current_power + 4.)), .35, 2.8)
            amplitude += contribution * current_detail * (ratio - 1.)
        current, source = current_low, source_low

    signed *= weight[..., None]
    deltas = {"signed": signed}
    if amplitude is not None:
        amplitude *= weight[..., None]
        signed_energy = float(np.linalg.norm(signed))
        amplitude_energy = float(np.linalg.norm(amplitude))
        common = min(signed_energy, amplitude_energy)
        deltas["amplitude"] = amplitude * (common / max(amplitude_energy, 1.e-8))
        deltas["equal-signed"] = signed * (common / max(signed_energy, 1.e-8))

    preserve = weight == 0.
    if smooth:
        h, w = anchor.shape[:2]
        sums = camera.blocks(anchor).sum(axis=1, dtype=np.int64).reshape(h // camera.scale, w // camera.scale, 3)
    outputs = {}
    for name, delta in deltas.items():
        proposal = np.clip(np.floor(anchor + delta + .5), 0, 255).astype(np.uint8)
        if smooth:
            outputs[name] = camera.project_smooth_sum_intervals(proposal, sums, sums, preserve=preserve)
        else:
            outputs[name] = camera.project_matching_sums(proposal, anchor, preserve=preserve)
    return outputs


def semantic_texture_mask(anchor_labels, donor_labels, weight, *, feather=4.):
    """Feather matching regions inside each semantic class. Class zero is protected."""
    anchor, donor = np.asarray(anchor_labels), np.asarray(donor_labels)
    weight = np.asarray(weight, dtype=np.float32)
    if (anchor.shape != weight.shape or donor.shape != weight.shape or weight.ndim != 2 or not weight.size
            or anchor.dtype.kind not in "iu" or donor.dtype.kind not in "iu" or np.any(anchor < 0)
            or np.any(donor < 0) or not np.isfinite(weight).all() or weight.min() < 0 or weight.max() > 1
            or not np.isfinite(feather) or feather <= 0):
        raise ValueError("Expected aligned nonnegative class labels, unit weights and positive feathering")
    use = (anchor == donor) & (anchor > 0) & (weight > 0)
    result = np.zeros_like(weight)
    for group in np.unique(anchor[use]):
        inside = use & (anchor == group)
        distance = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2,
                                         cv2.DIST_MASK_3)[1:-1, 1:-1]
        margin = np.minimum(1., distance / feather)
        result += weight * margin * margin * (3. - 2. * margin)
    return result


def compare_semantic_texture(camera, anchor, labels, layers, *, sigma=10., feather=4., mode=None):
    """Compare class-gated signed texture with a same-energy spatial control.

    Request one mode to project only that output while keeping energy matching.
    """
    anchor = np.asarray(anchor)
    if anchor.ndim != 3 or anchor.shape[-1] != 3 or not anchor.size or anchor.dtype != np.uint8:
        raise ValueError("Expected a nonempty BGR8 portrait")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a positive finite texture scale")
    if mode not in (None, "control", "semantic"):
        raise ValueError("Expected control, semantic, or both texture modes")
    spatial = np.zeros(anchor.shape[:2], np.float32)
    semantic = np.zeros_like(spatial)
    control = np.zeros(anchor.shape, np.float32)
    gated = np.zeros_like(control)
    for donor, donor_labels, weights in layers:
        donor, weights = np.asarray(donor), np.asarray(weights, dtype=np.float32)
        if donor.shape != anchor.shape or donor.dtype != np.uint8:
            raise ValueError("Expected an aligned BGR8 donor")
        compatible = semantic_texture_mask(labels, donor_labels, weights, feather=feather)
        spatial += weights
        if np.any(spatial > 1. + 1.e-6):
            raise ValueError("Texture layer weights must sum to at most one")
        semantic += compatible
        difference = donor.astype(np.float32) - anchor
        detail = difference - cv2.GaussianBlur(difference, (0, 0), sigma)
        control += detail * weights[..., None]
        gated += detail * compatible[..., None]

    energy = [float(np.linalg.norm(v)) for v in (control, gated)]
    common = min(energy)
    h, w = anchor.shape[:2]
    sums = camera.blocks(anchor).sum(axis=1, dtype=np.int64).reshape(h // camera.scale, w // camera.scale, 3)
    output = {}
    for name, change, mask, norm in (("control", control, spatial, energy[0]),
                                     ("semantic", gated, semantic, energy[1])):
        if mode is not None and name != mode:
            continue
        scaled = change * (common / max(norm, 1.e-8))
        proposal = np.clip(np.floor(anchor + scaled + .5), 0, 255).astype(np.uint8)
        output[name] = camera.project_smooth_sum_intervals(proposal, sums, sums, preserve=mask == 0.)
    return output


def limit_texture_change(camera, anchor, edited, maximum_change):
    """Limit pixel differences from an anchor while holding both images' common block sums."""
    first, second = np.asarray(anchor), np.asarray(edited)
    if (first.shape != second.shape or first.dtype != np.uint8 or second.dtype != np.uint8
            or isinstance(maximum_change, (bool, np.bool_)) or not isinstance(maximum_change, Integral)
            or not 0 <= maximum_change <= 255):
        raise ValueError("Expected matching BGR8 portraits and an integer pixel change limit")
    first_sums = camera.blocks(first).sum(axis=1, dtype=np.int64)
    second_sums = camera.blocks(second).sum(axis=1, dtype=np.int64)
    if not np.array_equal(first_sums, second_sums):
        raise ValueError("Texture change limiting needs identical block sums")

    delta = np.abs(first.astype(np.int16) - second).astype(np.uint8)
    observation = camera.forward(first)
    maximum = camera.blocks(delta).max(axis=1).reshape(observation.shape).max(axis=2).astype(np.int32)
    weights = np.minimum(255, (255 * int(maximum_change)) // np.maximum(maximum, 1)).astype(np.uint8)
    return camera.mix_preimages(observation, first, second, weights)


def _sums(camera, image, shape):
    return camera.blocks(image).sum(axis=1, dtype=np.int64).reshape(shape)


def _feasible_core(camera, proposal, outside, core, lower, upper):
    """Remove centre locks only in blocks that cannot reach their interval."""
    step = camera.scale
    h, w = core.shape
    by, bx = h//step, w//step
    preserve = outside | core
    locked = camera.blocks(np.where(preserve[..., None], proposal, 0).astype(np.uint8))
    fixed = locked.sum(axis=1, dtype=np.int64).reshape(by, bx, 3)
    free = (~preserve).reshape(by, step, bx, step).sum(axis=(1, 3), dtype=np.int64)
    ceiling = fixed + free[..., None]*255
    infeasible = np.any((upper < fixed) | (lower > ceiling), axis=-1)
    released = np.repeat(np.repeat(infeasible, step, axis=0), step, axis=1)
    return core & ~released


def _relax_infeasible_core(camera, proposal, anchor, outside, core):
    shape = (anchor.shape[0]//camera.scale, anchor.shape[1]//camera.scale, 3)
    totals = _sums(camera, anchor, shape)
    return _feasible_core(camera, proposal, outside, core, totals, totals)


def _part_window(mask, step, reach):
    yy, xx = np.where(mask > 0)
    pad = math.ceil(float(reach))+3

    def aligned(points, limit):
        lo = max(0, (int(points.min())-pad)//step*step)
        hi = min(limit, (int(points.max())+pad+step)//step*step)
        return slice(lo, hi)

    return aligned(yy, mask.shape[0]), aligned(xx, mask.shape[1])


def _warp_part(patch, mask, shift):
    proposal = warp_local(patch, mask[None], shift[None])
    proposal[mask == 0] = patch[mask == 0]
    return proposal


def apply_part_shift(camera, anchor, mask, shift, *, protect_core=.65, partial_core=False):
    """Move one part and restore the anchor's sensor sums within that part.

    With partial protection, a saturated block can release its own centre
    pixels while the feasible blocks retain their centre locks.
    """
    anchor = np.asarray(anchor)
    mask = np.asarray(mask, dtype=np.float32)
    shift = np.asarray(shift, dtype=np.float32)
    if (anchor.ndim != 3 or anchor.shape[2] != 3 or not anchor.size or anchor.dtype != np.uint8
            or mask.shape != anchor.shape[:2] or not np.isfinite(mask).all()
            or mask.min() < 0 or mask.max() > 1 or shift.shape != (2,)
            or not np.isfinite(shift).all() or not 0 < protect_core <= 1
            or any(size % camera.scale for size in anchor.shape[:2])):
        raise ValueError('Expected a block-aligned BGR8 image, one unit mask, and a finite xy shift')
    support = mask > 0
    if not support.any() or not shift.any():
        return anchor.copy(), False

    # Keep the warp's interpolation support inside an aligned crop so sums are
    # proportional to the original sensor layout and pixels outside can stay fixed.
    window = _part_window(mask, camera.scale, np.abs(shift).max())
    patch = anchor[window]
    weights = mask[window]
    proposal = _warp_part(patch, weights, shift)
    outside = weights == 0.
    core = weights >= protect_core
    if partial_core and core.any():
        core = _relax_infeasible_core(camera, proposal, patch, outside, core)
    protected = bool(core.any())
    if protected:
        try:
            repaired = camera.project_matching_sums(proposal, patch, preserve=outside | core)
        except ValueError:
            protected = False
    if not protected:
        repaired = camera.project_matching_sums(proposal, patch, preserve=outside)
    result = anchor.copy()
    result[window] = repaired
    return result, protected


def _divide_slack(needs, available):
    """Allocate integer slack proportionally without exceeding demand or room."""
    cumulative = np.cumsum(needs, axis=0, dtype=np.int64)
    total = cumulative[-1]
    budget = np.minimum(available, total)
    fraction = np.divide(cumulative, total, out=np.zeros(cumulative.shape, np.float64), where=total > 0)
    cuts = np.floor(fraction * budget).astype(np.int64)
    cuts[-1] = budget
    return np.minimum(needs, np.diff(cuts, axis=0, prepend=0))


def _part_replay_inputs(camera, observation, anchor, masks, protect_core):
    observation, anchor = np.asarray(observation), np.asarray(anchor)
    masks = np.asarray(masks, dtype=np.float32)
    step = camera.scale
    lower, upper = camera.bounds(observation)
    height, width = observation.shape[:2]
    if (anchor.shape != (height*step, width*step, 3) or anchor.dtype != np.uint8
            or masks.ndim != 3 or not masks.size or masks.shape[1:] != anchor.shape[:2]
            or not np.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1
            or np.any(np.count_nonzero(masks > 0, axis=0) > 1)
            or not 0 < protect_core <= 1):
        raise ValueError('Expected an aligned BGR8 anchor and disjoint masks with weights in [0, 1]')
    totals = _sums(camera, anchor, observation.shape)
    if np.any(totals < lower) or np.any(totals > upper):
        raise ValueError('The anchor must reproduce the observation')
    return anchor, masks, totals, lower, upper


def _project_part_families(camera, anchor, masks, totals, lower, upper, proposals, protect_core, *, smooth=False):
    step = camera.scale
    downward = np.zeros((len(masks), *totals.shape), dtype=np.int64)
    upward = np.zeros_like(downward)
    prepared = []
    for index, (window, variants) in enumerate(proposals):
        if window is None or not variants:
            prepared.append((None, None, variants))
            continue
        sensor = tuple(slice(axis.start//step, axis.stop//step) for axis in window)
        block_totals = totals[sensor]
        deltas = [_sums(camera, variant, block_totals.shape)-block_totals for variant in variants]
        downward[index][sensor] = -np.minimum(0, np.min(deltas, axis=0))
        upward[index][sensor] = np.maximum(0, np.max(deltas, axis=0))
        prepared.append((window, sensor, variants))

    downward = _divide_slack(downward, totals-lower)
    upward = _divide_slack(upward, upper-totals)
    project = camera.project_smooth_sum_intervals if smooth else camera.project_sum_intervals
    families = []
    for index, (window, sensor, variants) in enumerate(prepared):
        if window is None:
            families.append(tuple(anchor.copy() for _ in variants))
            continue
        strip = masks[index][window]
        outside = strip == 0.
        core = strip >= protect_core
        low = totals[sensor]-downward[index][sensor]
        high = totals[sensor]+upward[index][sensor]
        family = []
        for proposal in variants:
            locked = _feasible_core(camera, proposal, outside, core, low, high)
            repaired = project(proposal, low, high, preserve=outside | locked)
            result = anchor.copy()
            result[window] = repaired
            family.append(result)
        families.append(tuple(family))
    return families, downward, upward


def replay_safe_part_shifts(camera, observation, anchor, masks, shifts, *, protect_core=.65):
    """Move disjoint parts using separate allowances inside each quantizer bin."""
    anchor, masks, totals, lower, upper = _part_replay_inputs(camera, observation, anchor, masks, protect_core)
    shifts = np.asarray(shifts, dtype=np.float32)
    if (shifts.ndim != 3 or shifts.shape[0] != len(masks) or not shifts.shape[1]
            or shifts.shape[2] != 2 or not np.isfinite(shifts).all()):
        raise ValueError('Expected a finite xy shift per part choice')
    proposals = []
    for mask, case in zip(masks, shifts, strict=True):
        if not np.any(mask > 0):
            proposals.append((None, (None,)*len(case)))
            continue
        window = _part_window(mask, camera.scale, np.abs(case).max())
        proposals.append((window, [_warp_part(anchor[window], mask[window], shift) for shift in case]))
    return _project_part_families(camera, anchor, masks, totals, lower, upper, proposals, protect_core)


def replay_safe_part_edits(camera, observation, anchor, masks, families, *, protect_core=.65, smooth=False,
                           use_quantizer_slack=True):
    """Project arbitrary disjoint part edits into independently composable replay intervals."""
    anchor, masks, totals, lower, upper = _part_replay_inputs(camera, observation, anchor, masks, protect_core)
    if not use_quantizer_slack:
        lower = upper = totals
    proposals = []
    for mask, choices in zip(masks, families, strict=True):
        outside = mask == 0
        images = tuple(np.asarray(image) for image in choices)
        for image in images:
            if (image.shape != anchor.shape or image.dtype != np.uint8
                    or not np.array_equal(image[outside], anchor[outside])):
                raise ValueError('Each BGR8 edit must be confined to its part mask')
        if outside.all() or not images:
            proposals.append((None, images))
            continue
        window = _part_window(mask, camera.scale, 0)
        proposals.append((window, [image[window] for image in images]))
    return _project_part_families(camera, anchor, masks, totals, lower, upper, proposals, protect_core, smooth=smooth)


def blend_preimage_parts(camera, observation, anchor, masks, sources, *, use_quantizer_slack=True, protect_core=.8):
    """Feather parts from aligned preimages into independently composable choices."""
    anchor, masks, totals, lower, upper = _part_replay_inputs(camera, observation, anchor, masks, protect_core)
    proposals = []
    for mask, sources_for_part in zip(masks, sources, strict=True):
        choices = tuple(np.asarray(image) for image in sources_for_part)
        for image in choices:
            if image.shape != anchor.shape or image.dtype != np.uint8:
                raise ValueError('Expected aligned BGR8 part sources')
            sums = _sums(camera, image, totals.shape)
            if np.any(sums < lower) or np.any(sums > upper):
                raise ValueError('Each part source must reproduce the observation')
        if not choices or not np.any(mask > 0):
            proposals.append((None, (None,) * len(choices)))
            continue
        window = _part_window(mask, camera.scale, 0)
        pixels = anchor[window].astype(np.float32)
        weight = mask[window][..., None]
        variants = [np.floor(pixels + weight * (image[window] - pixels) + .5).astype(np.uint8) for image in choices]
        proposals.append((window, variants))
    if not use_quantizer_slack:
        lower = upper = totals
    families, _, _ = _project_part_families(camera, anchor, masks, totals, lower, upper, proposals,
                                            protect_core, smooth=True)
    return families


def paired_part_choices():
    """Cover every pair of levels for four three-level parts in nine choices."""
    return tuple((a, b, (a+b) % 3, (a+2*b) % 3) for a, b in product(range(3), repeat=2))


def _compatible_part_states(deltas, lower, upper):
    """Walk the finite choice tree and prune disjoint suffix sum intervals."""
    count = len(deltas)
    suffix_low = np.zeros((count+1, lower.size), np.int64)
    suffix_high = np.zeros_like(suffix_low)
    for part in range(count-1, -1, -1):
        suffix_low[part] = suffix_low[part+1] + deltas[part].min(axis=0)
        suffix_high[part] = suffix_high[part+1] + deltas[part].max(axis=0)
    if np.any(suffix_low[0] > upper) or np.any(suffix_high[0] < lower):
        return
    if not count:
        yield ()
        return

    path = []
    stack = [(iter(range(len(deltas[0]))), np.zeros_like(lower))]
    while stack:
        states, running = stack[-1]
        level = next(states, None)
        if level is None:
            stack.pop()
            if path:
                path.pop()
            continue
        after = len(stack)
        total = running + deltas[after-1][level]
        if np.any(total + suffix_low[after] > upper) or np.any(total + suffix_high[after] < lower):
            continue
        if after == count:
            yield (*path, level)
        else:
            path.append(level)
            stack.append((iter(range(len(deltas[after]))), total))


def _search_part_states(deltas, lower, upper):
    """Use batched sums for small products and a bounded traversal otherwise."""
    domains = tuple(range(len(options)) for options in deltas)
    count = math.prod(map(len, domains))
    # Do not allocate a dense table for large numbers of states or constraints.
    if count > 4096 or count * lower.size > 1_048_576:
        yield from _compatible_part_states(deltas, lower, upper)
        return
    states = tuple(product(*domains))
    index = np.asarray(states, dtype=np.intp)
    totals = np.zeros((count, lower.size), np.int64)
    for part, options in enumerate(deltas):
        totals += options[index[:, part]]
    allowed = np.all((totals >= lower) & (totals <= upper), axis=1)
    for state, valid in zip(states, allowed, strict=True):
        if valid:
            yield state


def ordered_part_choices(costs):
    """Yield each combination in increasing order of its summed part costs.

    Within each part, equal costs keep the supplied index order. Each grid
    position has a unique parent obtained by decrementing its first nonzero
    coordinate in sorted order. The heap needs only the current frontier.
    """
    weights = tuple(np.asarray(part, dtype=np.float64) for part in costs)
    if any(part.ndim != 1 or not np.isfinite(part).all() for part in weights):
        raise ValueError("Expected one vector of finite costs per part")
    if any(not len(part) for part in weights):
        return
    order = tuple(np.argsort(part, kind="stable") for part in weights)
    sorted_costs = tuple(part[indices] for part, indices in zip(weights, order, strict=True))
    start = (0,) * len(weights)
    queue = [(sum(float(part[0]) for part in sorted_costs), start)]
    while queue:
        _, position = heappop(queue)
        yield tuple(int(indices[index]) for indices, index in zip(order, position, strict=True))
        for axis, index in enumerate(position):
            if index + 1 < len(sorted_costs[axis]):
                child = (*position[:axis], index + 1, *position[axis + 1:])
                cost = sum(float(part[i]) for part, i in zip(sorted_costs, child, strict=True))
                heappush(queue, (cost, child))
            if index:
                break


def pair_interaction_order(states, costs, *, depth, repeat_penalty):
    """Rank a complete candidate bank while spreading early pair combinations.

    In the first ``depth`` positions, each earlier occurrence of a pair of
    settings adds ``repeat_penalty`` to a candidate sharing that pair. Ties in
    this prefix use input order. The rest of the bank follows the original
    costs in stable order.
    """
    states = np.asarray(states)
    costs = np.asarray(costs)
    if (states.ndim != 2 or not len(states) or states.shape[1] < 2 or states.dtype.kind not in 'iu'
            or costs.shape != (len(states),) or costs.dtype.kind not in 'iuf'
            or not np.isfinite(costs).all()
            or not isinstance(depth, Integral) or isinstance(depth, (bool, np.bool_))
            or not 0 <= depth <= len(states) or not math.isfinite(repeat_penalty) or repeat_penalty < 0.):
        raise ValueError("Expected integral part settings, finite costs, a valid depth, and a nonnegative penalty")

    codes = [np.unique(states[:, pair], axis=0, return_inverse=True)[1]
             for pair in combinations(range(states.shape[1]), 2)]
    counts = [np.zeros(int(code.max()) + 1, dtype=np.int64) for code in codes]
    taken = np.zeros(len(states), dtype=bool)
    priorities = np.empty(len(states), dtype=np.result_type(costs.dtype, np.float32))
    order = []
    for _ in range(depth):
        priorities.fill(0.)
        for code, count in zip(codes, counts, strict=True):
            priorities += count[code]
        priorities *= repeat_penalty
        priorities += costs
        priorities[taken] = np.inf
        selected = int(np.argmin(priorities))
        order.append(selected)
        taken[selected] = True
        for code, count in zip(codes, counts, strict=True):
            count[code[selected]] += 1
    remainder = np.argsort(costs, kind='stable')
    order.extend(remainder[~taken[remainder]].tolist())
    return order


def spread_ordered_choices(count):
    """Visit both ends, then bisect the remaining rank intervals in rounds.

    The order spreads trials over the supplied rank range and eventually
    visits every index exactly once. It makes no assumption about a linear
    distance between the options at those indices.
    """
    if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 0:
        raise ValueError("Expected a nonnegative number of ranked choices")
    if not count:
        return
    yield 0
    if count == 1:
        return
    last = int(count) - 1
    yield last
    queue = deque([(0, last)])
    while queue:
        left, right = queue.popleft()
        if right - left > 1:
            center = (left + right) // 2
            yield center
            queue.extend(((left, center), (center, right)))


def balanced_eye_part_choices(anchor_count, donor_count, *, start=0):
    """Enumerate all anchor/left/right choices with balanced early pages.

    Each donor-count page visits every donor once per side and uses each
    anchor equally. The first donor-count squared choices visit every
    left/right pair once, and visit every anchor/donor pair on both sides.
    An ordinal can be resumed without enumerating earlier choices.
    """
    if (not all(isinstance(n, Integral) and not isinstance(n, (bool, np.bool_))
                for n in (anchor_count, donor_count, start))
            or anchor_count < 4 or anchor_count & (anchor_count-1)
            or donor_count < anchor_count or donor_count % anchor_count):
        raise ValueError("Expected at least four power-of-two anchors and a multiple of that many donors")
    anchors, donors, first = int(anchor_count), int(donor_count), int(start)
    count = anchors * donors**2
    if not 0 <= first <= count:
        raise ValueError("Eye composition ordinal out of range")

    width = anchors.bit_length()-1
    sizes = ((3,) + (2,)*((width-3)//2)) if width % 2 else (2,)*(width//2)
    twist = []
    for ordinal in range(anchors):
        # On each two- or three-bit group, multiply by x modulo x^n+x+1.
        # Both this map and its XOR with the identity are permutations.
        bits, mapped, offset = ordinal, 0, 0
        for size in sizes:
            carry = (bits >> (size-1)) & 1
            shifted = ((bits << 1) & ((1 << size)-1)) ^ (3*carry)
            mapped |= shifted << offset
            offset += size
            bits >>= size
        twist.append(mapped)

    blocks = donors//anchors
    for index in range(first, count):
        page, left = divmod(index, donors)
        rotation, diagonal = divmod(page, donors)
        block_shift, low_shift = divmod(diagonal, anchors)
        block, low = divmod(left, anchors)
        right_low = low ^ low_shift
        right = ((block+block_shift) % blocks)*anchors + right_low
        yield low ^ twist[right_low] ^ rotation, left, right


def balanced_eye_shift_choices(axis_count, *, start=0):
    """Enumerate x and y shift indices for both eyes with balanced prefixes.

    Each axis-count block visits every index on each axis. Each square-sized
    page visits every value pair for any two of the four axes exactly once.
    All pages together exhaust the four-axis grid, with direct ordinal resume.
    """
    if (not all(isinstance(n, Integral) and not isinstance(n, (bool, np.bool_))
                for n in (axis_count, start))
            or axis_count < 5 or math.gcd(axis_count, 6) != 1):
        raise ValueError("Expected at least five shift indices and a count coprime to six")
    side, first = int(axis_count), int(start)
    count = side**4
    if not 0 <= first <= count:
        raise ValueError("Eye shift ordinal out of range")

    for ordinal in range(first, count):
        page, position = divmod(ordinal, side**2)
        row, x = divmod(position, side)
        offset_x, offset_y = divmod(page, side)
        y = (x + row) % side
        # The determinants of all two-axis projections are ±1 or ±2.
        yield x, y, (x + y + offset_x) % side, (x + 2*y + offset_y) % side


def balanced_part_triplets(choice_count, *, start=0):
    """Stream three local choice axes with complete pair coverage per page.

    A page of choice_count squared entries visits every choice pair for
    any two axes once. Pages alternate modular offsets around zero and
    together enumerate every triplet once. Start is a global ordinal.
    """
    if (not all(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
                for value in (choice_count, start)) or choice_count < 1):
        raise ValueError("Expected a positive local choice count and an integer ordinal")
    side = int(choice_count)
    count = side ** 3
    if not 0 <= start <= count:
        raise ValueError("Local part ordinal out of range")

    for ordinal in range(int(start), count):
        page, position = divmod(ordinal, side ** 2)
        diagonal, left = divmod(position, side)
        right = (left + diagonal) % side
        offset = (page + 1) // 2 if page % 2 else -(page // 2)
        yield left, right, (left + right + offset) % side


def staged_eye_shift_choices(axis_count, nearby_count, *, cursor=0):
    """Expand a nearby shift grid into the full grid without repeating recipes.

    The index on each axis is ordered from the observation's best estimate
    outward. Yield a resume cursor and four shift indices. Cursors number
    the two underlying grids consecutively and can skip duplicates.
    """
    if (not all(isinstance(n, Integral) and not isinstance(n, (bool, np.bool_))
                for n in (axis_count, nearby_count, cursor))
            or not 5 <= nearby_count < axis_count
            or math.gcd(axis_count, 6) != 1 or math.gcd(nearby_count, 6) != 1):
        raise ValueError("Expected nested shift counts of at least five and coprime to six")
    side, nearby, start = int(axis_count), int(nearby_count), int(cursor)
    boundary = nearby**4
    if not 0 <= start <= boundary + side**4:
        raise ValueError("Eye shift cursor out of range")
    if start < boundary:
        yield from enumerate(balanced_eye_shift_choices(nearby, start=start), start)
    first = max(0, start-boundary)
    for ordinal, shifts in enumerate(balanced_eye_shift_choices(side, start=first), boundary+first):
        if max(shifts) >= nearby:
            yield ordinal, shifts


def best_ordered_part_choices(policies):
    """Stream a common recipe lattice by its lowest cost across policies.

    A recipe is emitted only by the earliest policy attaining its minimum
    cost. Other appearances of that recipe require no retained visited set.
    """
    banks = tuple(tuple(np.asarray(axis, dtype=np.float64) for axis in policy) for policy in policies)
    if not banks:
        raise ValueError("Expected at least one scoring policy")
    shape = tuple(axis.shape for axis in banks[0])
    if any(tuple(axis.shape for axis in bank) != shape
           or any(axis.ndim != 1 or not np.isfinite(axis).all() for axis in bank) for bank in banks):
        raise ValueError("Expected matching finite cost vectors in every scoring policy")

    def price(bank, choice):
        return sum(float(axis[i]) for axis, i in zip(bank, choice, strict=True))

    def scored(bank, policy):
        for choice in ordered_part_choices(bank):
            yield price(bank, choice), policy, choice

    streams = [scored(bank, policy) for policy, bank in enumerate(banks)]
    for cost, policy, choice in merge(*streams, key=lambda row: row[:2]):
        owner = min((price(bank, choice), i) for i, bank in enumerate(banks))
        if owner == (cost, policy):
            yield choice


def add_preimage_edits(camera, anchor, edits):
    """Add signed edits that share an anchor's block sums, including overlaps.

    Unclipped sums already match by linearity. If addition exceeds the RGB8
    range, repair the block sums using only pixels edited by the inputs.
    """
    anchor = np.asarray(anchor)
    if anchor.ndim != 3 or anchor.shape[2] != 3 or anchor.dtype != np.uint8 or not anchor.size:
        raise ValueError("Expected a nonempty BGR8 anchor")
    step = camera.scale
    if any(size % step for size in anchor.shape[:2]):
        raise ValueError("Sharp height and width must be multiples of scale")
    combined = anchor.astype(np.int64)
    support = np.zeros(anchor.shape[:2], dtype=bool)
    for edit in edits:
        image = np.asarray(edit)
        if image.shape != anchor.shape or image.dtype != np.uint8:
            raise ValueError("Each edit must match the BGR8 anchor")
        changed = image[..., 0] != anchor[..., 0]
        changed |= image[..., 1] != anchor[..., 1]
        changed |= image[..., 2] != anchor[..., 2]
        if not changed.any():
            continue
        # Compare per-channel sums only in complete blocks containing edits.
        # Every other block is identical by the pixel comparison above.
        window = _part_window(changed, step, 0.)
        delta = image[window].astype(np.int16) - anchor[window]
        height, width = delta.shape[:2]
        sums = delta.reshape(height//step, step, width//step, step, 3).sum(axis=(1, 3), dtype=np.int64)
        if np.any(sums):
            raise ValueError("Each edit must keep the anchor's integer block sums")
        combined[window] += delta
        support |= changed

    if combined.min() >= 0 and combined.max() <= 255:
        return combined.astype(np.uint8)
    clipped = np.clip(combined, 0, 255).astype(np.uint8)
    return camera.project_matching_sums(clipped, anchor, preserve=~support)


def compose_disjoint_preimage_choices(camera, anchor, masks, families, choices):
    """Reuse verified exact-sum part patches across a stream of compositions."""
    anchor, masks = np.asarray(anchor), np.asarray(masks)
    step = camera.scale
    if (anchor.ndim != 3 or anchor.shape[2] != 3 or anchor.dtype != np.uint8 or not anchor.size
            or any(size % step for size in anchor.shape[:2]) or masks.ndim != 3
            or not len(masks) or masks.shape[1:] != anchor.shape[:2] or masks.dtype != np.bool_
            or np.any(np.count_nonzero(masks, axis=0) > 1)):
        raise ValueError("Expected a block-aligned BGR8 anchor and disjoint boolean part masks")
    anchor = anchor.copy()
    windows = []
    for mask, family in zip(masks, families, strict=True):
        patches = []
        window = _part_window(mask, step, 0.) if mask.any() else np.s_[:0, :0]
        base = anchor[window]
        local_mask = mask[window].copy()
        outside = ~mask
        fixed = anchor[outside]
        totals = camera.blocks(base).sum(axis=1, dtype=np.int64) if base.size else None
        for edit in family:
            image = np.asarray(edit)
            if image.shape != anchor.shape or image.dtype != np.uint8 or not np.array_equal(image[outside], fixed):
                raise ValueError("Each BGR8 edit must be confined to its part mask")
            patch = image[window]
            if totals is not None and not np.array_equal(camera.blocks(patch).sum(axis=1, dtype=np.int64), totals):
                raise ValueError("Each edit must keep the anchor's integer block sums")
            patches.append(patch.copy())
        windows.append((window, local_mask, patches))

    for indices in choices:
        result = anchor.copy()
        for index, (window, mask, patches) in zip(indices, windows, strict=True):
            if (not isinstance(index, Integral) or isinstance(index, (bool, np.bool_))
                    or not 0 <= index < len(patches)):
                raise ValueError("Preimage choice out of range")
            np.copyto(result[window], patches[index], where=mask[..., None])
        yield result


def warp_preimage_edit(camera, anchor, edited, matrix, support, *, detail_matrix=None, detail_scale=3.):
    """Move an edit's signed detail with fixed exterior pixels and sensor sums.

    Both affine matrices map source coordinates to destination coordinates.
    With a detail matrix, subtract a Gaussian-smoothed residual and transform
    the smoothed part and remaining detail independently. The anchor stays in
    place, including its low-frequency color and lighting.
    """
    anchor, edited = np.asarray(anchor), np.asarray(edited)
    support = np.asarray(support)

    def checked_affine(values):
        affine = np.asarray(values, dtype=np.float32)
        if (affine.shape != (2, 3) or not np.isfinite(affine).all()
                or np.linalg.det(affine[:, :2]) == 0.):
            raise ValueError("Expected an invertible affine matrix")
        return affine

    if (anchor.ndim != 3 or anchor.shape[2] != 3 or not anchor.size or anchor.dtype != np.uint8
            or edited.shape != anchor.shape or edited.dtype != np.uint8
            or support.shape != anchor.shape[:2] or support.dtype != np.bool_):
        raise ValueError("Expected matching BGR8 portraits and boolean support")

    matrix = checked_affine(matrix)
    if detail_matrix is not None:
        detail_matrix = checked_affine(detail_matrix)
        if not np.isfinite(detail_scale) or detail_scale <= 0.:
            raise ValueError("Expected a finite positive detail scale")
    single = detail_matrix is None or np.array_equal(matrix, detail_matrix)
    window = np.s_[:, :]
    if (single and np.array_equal(matrix[:, :2], np.eye(2, dtype=np.float32))
            and not any(size % camera.scale for size in anchor.shape[:2]) and support.any()):
        # Translating a zero-extended residual is independent of the crop
        # origin. Retain whole blocks for the integer repair.
        window = _part_window(support, camera.scale, 0.)
    patch, support = anchor[window], support[window]
    size = patch.shape[1::-1]

    def resample(values, affine):
        return cv2.warpAffine(values, affine, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    residual = edited[window].astype(np.float32) - patch
    residual[~support] = 0.
    if single:
        moved = resample(residual, matrix)
    else:
        coarse = cv2.GaussianBlur(residual, (0, 0), detail_scale, borderType=cv2.BORDER_CONSTANT)
        moved = resample(coarse, matrix) + resample(residual - coarse, detail_matrix)

    moved[~support] = 0.
    proposal = np.clip(np.rint(patch + moved), 0, 255).astype(np.uint8)
    repaired = camera.project_matching_sums(proposal, patch, preserve=~support)
    if patch.shape == anchor.shape:
        return repaired
    result = anchor.copy()
    result[window] = repaired
    return result


def deform_preimage_texture(camera, photo, geometry, *, preserve=None, detail=None, detail_scale=3., opencl=False):
    """Remap a portrait's geometry and optional fine texture under exact block sums.

    Both motion fields are inverse xy displacements. The geometry field moves
    the whole image. When supplied, the detail field moves only the residual
    above the Gaussian-smoothed image.
    """
    photo = np.asarray(photo)
    if photo.ndim != 3 or photo.shape[2] != 3 or not photo.size or photo.dtype != np.uint8:
        raise ValueError("Expected a nonempty BGR8 portrait")
    source = photo.astype(np.float32)
    option = dict(interpolation=cv2.INTER_LINEAR, opencl=opencl)
    moved = remap_compensation(source, geometry, **option)
    if detail is not None:
        if not np.isfinite(detail_scale) or detail_scale <= 0.:
            raise ValueError("Expected a finite positive detail scale")
        if not np.array_equal(detail, geometry):
            high = source - cv2.GaussianBlur(source, (0, 0), detail_scale)
            moved += remap_compensation(high, detail, **option) - remap_compensation(high, geometry, **option)
    proposal = np.clip(np.rint(moved), 0, 255).astype(np.uint8)
    if preserve is not None:
        preserve = np.asarray(preserve)
        if preserve.shape != photo.shape[:2] or preserve.dtype != np.bool_:
            raise ValueError("Preserve mask must be a boolean image matching the proposal")
        proposal[preserve] = photo[preserve]
    return camera.project_matching_sums(proposal, photo, preserve=preserve)


def part_combinations(camera, anchor, families, *, choices=None, observation=None, compatible_only=False):
    """Yield all tuples of exact choices, using the anchor as each zero choice.

    Validate the local edits once. Parts may share sensor blocks if they never
    edit the same pixel. With an observation, certify the minimum and maximum
    possible sum across all combinations. Otherwise each part keeps exact sums.
    With compatible_only and an observation, emit every compatible choice in
    product order, including combinations whose constituent changes cancel.
    Explicit choices are filtered in their supplied order.
    """
    if compatible_only and observation is None:
        raise ValueError("Filtering compatible parts requires an observation")
    anchor = np.asarray(anchor)
    sums = camera.blocks(anchor).sum(axis=1, dtype=np.int64)
    minimum, maximum = sums.copy(), sums.copy()
    parts = []
    option_sums = []
    covered = np.zeros(anchor.shape[:2], dtype=bool)
    for family in families:
        images = tuple(np.asarray(image) for image in family)
        support = np.zeros_like(covered)
        least, greatest = np.zeros_like(sums), np.zeros_like(sums)
        if compatible_only:
            deltas = [np.zeros_like(sums)]
        for image in images:
            if image.shape != anchor.shape or image.dtype != np.uint8:
                raise ValueError("Each part choice must keep the anchor shape and BGR8 pixels")
            delta = camera.blocks(image).sum(axis=1, dtype=np.int64)-sums
            if observation is None and np.any(delta):
                raise ValueError("Each part choice must keep every channel block sum")
            if compatible_only:
                deltas.append(delta)
            least = np.minimum(least, delta)
            greatest = np.maximum(greatest, delta)
            support |= np.any(image != anchor, axis=2)
        if np.any(covered & support):
            raise ValueError("Part choices from different families must edit disjoint pixels")
        covered |= support
        minimum += least
        maximum += greatest
        parts.append((support, (anchor[support], *(image[support] for image in images))))
        if compatible_only:
            option_sums.append(np.stack(deltas))
    filter_explicit = False
    if observation is not None:
        observation = np.asarray(observation)
        lower, upper = camera.bounds(observation)
        if anchor.shape != (observation.shape[0]*camera.scale, observation.shape[1]*camera.scale, 3):
            raise ValueError('Observation dimensions do not match the anchor and scale')
        lower, upper = lower.ravel(), upper.ravel()
        affected = (minimum < lower) | (maximum > upper)
        if np.any(affected):
            if not compatible_only:
                raise ValueError('Some part choices exceed the observation bounds when combined')
            if np.any(lower > upper):
                return
            lower, upper = (lower-sums)[affected], (upper-sums)[affected]
            option_sums = [deltas[:, affected] for deltas in option_sums]
            if choices is None:
                choices = _search_part_states(option_sums, lower, upper)
            else:
                filter_explicit = True
    if choices is None:
        choices = product(*(range(len(values)) for _, values in parts))
    for picks in choices:
        if (len(picks) != len(parts) or any(not isinstance(pick, Integral) or not 0 <= pick < len(values)
                                             for pick, (_, values) in zip(picks, parts, strict=True))):
            raise ValueError("A combination must select one valid level for every part")
        if filter_explicit:
            total = sum((deltas[pick] for deltas, pick in zip(option_sums, picks, strict=True)), np.zeros_like(lower))
            if np.any(total < lower) or np.any(total > upper):
                continue
        result = anchor.copy()
        for index, (support, pixels) in zip(picks, parts, strict=True):
            result[support] = pixels[index]
        yield picks, result

"""Compose disjoint local portrait edits while retaining exact sensor sums."""

from itertools import product
from numbers import Integral
import math

import cv2
import numpy as np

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
    anchor = np.asarray(anchor)
    donor = np.asarray(donor)
    mask = np.asarray(mask, dtype=np.float32)
    if (anchor.ndim != 3 or anchor.shape[2] != 3 or not anchor.size or anchor.shape != donor.shape
            or anchor.dtype != np.uint8 or donor.dtype != np.uint8):
        raise ValueError("Expected two matching BGR8 portraits")
    if mask.shape != anchor.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError("Expected one spatial weight in [0, 1] per pixel")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a positive finite texture scale")
    delta = donor.astype(np.float32) - anchor
    band = delta - cv2.GaussianBlur(delta, (0, 0), sigma)
    proposed = np.clip(np.floor(anchor + band * mask[:, :, None] + .5), 0, 255).astype(np.uint8)
    return camera.project_matching_sums(proposed, anchor, preserve=mask == 0)


def _relax_infeasible_core(camera, proposal, anchor, outside, core):
    """Remove centre locks only in sensor blocks that cannot keep their sums."""
    step = camera.scale
    h, w = core.shape
    by, bx = h//step, w//step
    preserve = outside | core
    locked = camera.blocks(np.where(preserve[..., None], proposal, 0).astype(np.uint8))
    lower = locked.sum(axis=1, dtype=np.int64).reshape(by, bx, 3)
    free = (~preserve).reshape(by, step, bx, step).sum(axis=(1, 3), dtype=np.int64)
    upper = lower + free[..., None]*255
    totals = camera.blocks(anchor).sum(axis=1, dtype=np.int64).reshape(by, bx, 3)
    infeasible = np.any((totals < lower) | (totals > upper), axis=-1)
    released = np.repeat(np.repeat(infeasible, step, axis=0), step, axis=1)
    return core & ~released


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
    yy, xx = np.where(support)
    pad = math.ceil(float(np.abs(shift).max()))+3
    step = camera.scale

    def aligned(points, limit):
        lo = max(0, (int(points.min())-pad)//step*step)
        hi = min(limit, (int(points.max())+pad+step)//step*step)
        return slice(lo, hi)

    window = aligned(yy, anchor.shape[0]), aligned(xx, anchor.shape[1])
    patch = anchor[window]
    weights = mask[window]
    proposal = warp_local(patch, weights[None], shift[None])
    outside = weights == 0.
    proposal[outside] = patch[outside]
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


def paired_part_choices():
    """Cover every pair of levels for four three-level parts in nine choices."""
    return tuple((a, b, (a+b) % 3, (a+2*b) % 3) for a, b in product(range(3), repeat=2))


def part_combinations(camera, anchor, families, *, choices=None):
    """Yield all tuples of exact choices, using the anchor as each zero choice.

    Validate the local edits once. Parts may share sensor blocks if they never
    edit the same pixel. Each part has zero net change in every channel block,
    so any combination preserves the same camera sums without reprojection.
    """
    anchor = np.asarray(anchor)
    sums = camera.blocks(anchor).sum(axis=1, dtype=np.int64)
    parts = []
    covered = np.zeros(anchor.shape[:2], dtype=bool)
    for family in families:
        images = tuple(np.asarray(image) for image in family)
        support = np.zeros_like(covered)
        for image in images:
            if (image.shape != anchor.shape or image.dtype != np.uint8
                    or not np.array_equal(camera.blocks(image).sum(axis=1, dtype=np.int64), sums)):
                raise ValueError("Each part choice must keep the anchor shape and every channel block sum")
            support |= np.any(image != anchor, axis=2)
        if np.any(covered & support):
            raise ValueError("Part choices from different families must edit disjoint pixels")
        covered |= support
        parts.append((support, (anchor[support], *(image[support] for image in images))))
    if choices is None:
        choices = product(*(range(len(values)) for _, values in parts))
    for picks in choices:
        if (len(picks) != len(parts) or any(not isinstance(pick, Integral) or not 0 <= pick < len(values)
                                             for pick, (_, values) in zip(picks, parts, strict=True))):
            raise ValueError("A combination must select one valid level for every part")
        result = anchor.copy()
        for index, (support, pixels) in zip(picks, parts, strict=True):
            result[support] = pixels[index]
        yield picks, result

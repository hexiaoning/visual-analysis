"""Compose disjoint local portrait edits while retaining exact sensor sums."""

from itertools import product

import cv2
import numpy as np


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


def part_combinations(camera, anchor, families):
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
    for picks in product(*(range(len(values)) for _, values in parts)):
        result = anchor.copy()
        for index, (support, pixels) in zip(picks, parts, strict=True):
            result[support] = pixels[index]
        yield picks, result

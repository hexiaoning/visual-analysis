"""Preserve each tile's signed RGB gradients while matching exact camera sums."""

from numbers import Integral

import numpy as np

from portrait_preimage import BlockMeanCamera


_CONTRAST_STEPS = 1024


def project_common_contrast(camera, observation, draft, exact, *, subdivisions=1):
    """Match the exact image's tile sums with one RGB contrast slope per tile.

    Before rounding, pixels in a channel have the form target_mean plus the
    draft's centered pixels times a common contrast in [0, 1]. The slope is
    the largest feasible multiple of 1/1024. Each rounded pixel differs from
    the affine prediction by less than one gray level. Returns the replay
    raster and the integer slopes on the subdivided sensor grid.
    """
    draft = np.asarray(draft)
    exact = np.asarray(exact)
    if (draft.shape != exact.shape or draft.dtype != np.uint8 or not camera.contains(observation, exact)
            or isinstance(subdivisions, (bool, np.bool_)) or not isinstance(subdivisions, Integral)
            or subdivisions < 1 or camera.scale % subdivisions):
        raise ValueError("Expected matching RGB8 images, exact replay, and a divisor of the camera scale")
    side = camera.scale // subdivisions
    tile = camera if side == camera.scale else BlockMeanCamera(side)
    pixels = tile.blocks(draft)
    size = side**2
    if size > np.iinfo(np.int64).max // (255 * _CONTRAST_STEPS):
        raise ValueError("Tile sums exceed the int64 contrast range")

    total = pixels.sum(axis=1, dtype=np.int64)
    target = tile.blocks(exact).sum(axis=1, dtype=np.int64)
    centered = size*pixels.astype(np.int64) - total[:, None]
    low = -centered.min(axis=1)
    high = centered.max(axis=1)
    room = (_CONTRAST_STEPS*target, _CONTRAST_STEPS*(255*size-target))
    # Zero span imposes no limit. All other inequalities are integer bounds
    # on the same slope, including the cases where a tile is black or white.
    limits = [np.where(span == 0, _CONTRAST_STEPS, budget//np.maximum(span, 1))
              for span, budget in zip((low, high), room, strict=True)]
    slopes = np.minimum(_CONTRAST_STEPS, np.minimum(*limits)).reshape(-1, 3).min(axis=1)
    q = np.repeat(slopes, 3)
    scaled = q[:, None]*centered + _CONTRAST_STEPS*target[:, None]

    # Rounding debts in descending fractional order also preserves nonstrict
    # channel ordering, since pixels within an integer bin share the floor.
    values, fractional = np.divmod(scaled, _CONTRAST_STEPS*size)
    remainder = target - values.sum(axis=1, dtype=np.int64)
    order = np.argsort(-fractional, axis=1, kind="stable")
    increment = np.arange(size)[None, :] < remainder[:, None]
    np.put_along_axis(values, order, np.take_along_axis(values, order, axis=1)+increment, axis=1)
    shape = (draft.shape[0]//side, draft.shape[1]//side, 3)
    return tile.image(values, shape), slopes.reshape(shape[:2])

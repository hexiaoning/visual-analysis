"""Keep smooth replay corrections within each block's required pixel range."""

import numpy as np

from portrait_neutral_preimage import _balance_rows, _tiles


def limit_feather_correction(camera, observation, draft, smooth, stable):
    """Bound correction relative to a feathered draft, locking feasible shadows.

    The nearest admissible channel sum determines the size of the repair.
    Smooth proposals can distribute that repair with two levels of slack over
    the minimum maximum pixel change.
    """
    lower, upper = camera.bounds(observation)
    rows = camera.blocks(draft).astype(np.int16)
    totals = rows.sum(axis=1, dtype=np.int64)
    target = np.clip(totals, lower.ravel(), upper.ravel())
    needs_repair = np.flatnonzero(target != totals)
    if not len(needs_repair):
        return draft.copy()

    fixed = _tiles(stable, camera.scale)
    dark = _tiles(draft.max(axis=2) <= 24, camera.scale)
    protected = np.repeat(fixed | dark, 3, axis=0)
    locked_sum = np.sum(rows, where=protected, axis=1, dtype=np.int64)
    ceiling = locked_sum + 255 * (~protected).sum(axis=1)
    conflicts = (target < locked_sum) | (target > ceiling)
    released = conflicts.reshape(-1, 3).any(axis=1)
    protected = np.repeat(fixed | (dark & ~released[:, None]), 3, axis=0)[needs_repair]
    starting = rows[needs_repair]
    amount = (target - totals)[needs_repair]
    direction_capacity = np.where(amount[:, None] > 0, 255 - starting, starting)
    capacity = np.where(protected, 0, direction_capacity)
    if np.any(capacity.sum(axis=1, dtype=np.int64) < np.abs(amount)):
        raise ValueError("Stable pixels conflict with the camera observation")

    left = np.zeros(len(starting), dtype=np.int16)
    right = np.full_like(left, 255)
    for _ in range(8):
        middle = (left + right) // 2
        enough = np.minimum(capacity, middle[:, None]).sum(axis=1, dtype=np.int64) >= np.abs(amount)
        left = np.where(enough, left, middle + 1)
        right = np.where(enough, middle, right)
    radius = np.where(protected, 0, (right + 2)[:, None])
    pixel_low = np.maximum(0, starting - radius)
    pixel_high = np.minimum(255, starting + radius)
    smooth_rows = camera.blocks(smooth)[needs_repair].astype(np.int16)
    seed = np.clip(smooth_rows, pixel_low, pixel_high)
    rows[needs_repair] = _balance_rows(seed, pixel_low, pixel_high, target[needs_repair])
    return camera.image(rows, lower.shape)

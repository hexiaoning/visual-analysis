"""Protect selected signed portrait edges under exact block-camera replay."""

import numpy as np


def _tile_planes(image, side):
    h, w = image.shape
    return image.reshape(h//side, side, w//side, side).transpose(0, 2, 1, 3).reshape(-1, side**2)


def _rank_edges(horizontal, vertical, h, w, side):
    pixels = np.arange(side**2).reshape(side, side)
    a = np.r_[pixels[:, :-1].ravel(), pixels[:-1].ravel()]
    b = np.r_[pixels[:, 1:].ravel(), pixels[1:].ravel()]
    columns = np.flatnonzero(np.arange(w) % side != side-1)
    rows = np.flatnonzero(np.arange(h) % side != side-1)
    east = horizontal[:, columns].reshape(h//side, side, w//side, side-1).transpose(0, 2, 1, 3)
    south = vertical[rows].reshape(h//side, side-1, w//side, side).transpose(0, 2, 1, 3)
    count = (h//side)*(w//side)
    value = np.column_stack((east.reshape(count, -1), south.reshape(count, -1)))
    order = np.argsort(-value, axis=1, kind="stable")
    local = np.full((count, side**2), len(a), dtype=np.int32)
    batch = np.arange(count)[:, None]
    position = np.arange(len(a))[None, :]
    np.minimum.at(local, (batch, a[order]), position)
    np.minimum.at(local, (batch, b[order]), position)
    return local, np.count_nonzero(value > 0., axis=1)


def _block_intervals(rows, selected, lower, upper, shift_limit, neutral):
    k = selected.sum(axis=1, dtype=np.int64)[:, None]
    free = rows.shape[-1] - k
    take = selected[:, None, :]
    occupied = rows.sum(axis=2, where=take, dtype=np.int64)
    divisor = np.maximum(k, 1)
    low = np.maximum(-rows.min(axis=2, where=take, initial=255),
                     -np.floor_divide(occupied + 255*free - lower, divisor))
    high = np.minimum(255-rows.max(axis=2, where=take, initial=0),
                      np.floor_divide(upper - occupied, divisor))
    low, high = np.maximum(low, -shift_limit), np.minimum(high, shift_limit)
    if neutral:
        low, high = low.max(axis=1, keepdims=True), high.min(axis=1, keepdims=True)
    return k, np.where(k, low, 0), np.where(k, high, 0)


def _joined_shifts(east, south, guard, side, lo, hi, count, preferred):
    h, w = guard.shape
    rows, columns = h//side, w//side
    cells = np.arange(rows*columns).reshape(rows, columns)
    x = np.arange(side-1, w-1, side)
    y = np.arange(side-1, h-1, side)
    across_x = east[:, x]*guard[:, x]*guard[:, x+1]
    across_y = south[y]*guard[y]*guard[y+1]
    strength = np.r_[across_x.reshape(rows, side, columns-1).sum(axis=1).ravel(),
                     across_y.reshape(rows-1, columns, side).sum(axis=2).ravel()]
    before = np.r_[cells[:, :-1].ravel(), cells[:-1].ravel()]
    after = np.r_[cells[:, 1:].ravel(), cells[1:].ravel()]
    parent = np.arange(len(lo))
    low, high = lo.copy(), hi.copy()
    mass = count.ravel().copy()
    total = preferred * count

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    live = np.flatnonzero(strength > 0.)
    for idx in live[np.argsort(-strength[live], kind="stable")]:
        a, b = root(before[idx]), root(after[idx])
        if a == b:
            continue
        if mass[a] < mass[b]:
            a, b = b, a
        left, right = np.maximum(low[a], low[b]), np.minimum(high[a], high[b])
        if np.any(left > right):
            continue
        parent[b] = a
        mass[a] += mass[b]
        total[a] += total[b]
        low[a], high[a] = left, right
    leaders = np.fromiter((root(i) for i in range(len(parent))), dtype=np.intp, count=len(parent))
    rounded = np.rint(total/np.maximum(mass[:, None], 1))
    return np.clip(rounded, low, high)[leaders].astype(np.int16)


def protect_draft_edges(camera, observation, draft, anchor, horizontal, vertical, *,
                        maximum_fraction=.48, shift_limit=48, neutral=False, join_boundaries=False,
                        join_slack=None):
    """Return an exact image, the locked pixels and the protected edge count per block.

    An edge consumes both endpoints in its camera block. For a ranked prefix,
    all participating pixels share an additive shift per channel. The longest
    feasible prefix is found independently in each block. When joining
    boundaries, compatible blocks share their shifts to retain additional
    boundary-crossing gradients. A join slack bounds their move away from the
    independent per-block shift.
    """
    obs, base, prior = map(np.asarray, (observation, draft, anchor))
    east, south = np.asarray(horizontal, dtype=np.float32), np.asarray(vertical, dtype=np.float32)
    side = camera.scale
    if (base.ndim != 3 or not base.size or base.shape[2] != 3 or base.dtype != np.uint8
            or base.shape != prior.shape or prior.dtype != np.uint8
            or obs.ndim != 3 or obs.shape[2] != 3 or obs.dtype != np.uint8
            or base.shape[:2] != (obs.shape[0]*side, obs.shape[1]*side)
            or east.shape != (base.shape[0], base.shape[1]-1)
            or south.shape != (base.shape[0]-1, base.shape[1])
            or not np.isfinite(east).all() or not np.isfinite(south).all()
            or np.any(east < 0.) or np.any(south < 0.)
            or not np.isfinite(maximum_fraction) or not 0. < maximum_fraction <= 1.
            or type(shift_limit) is not int or not 0 <= shift_limit <= 255
            or (join_slack is not None and (type(join_slack) is not int or not 0 <= join_slack <= 255))):
        raise ValueError("Expected matching BGR rasters, finite edge priorities and valid guard limits")
    if not camera.contains(obs, prior):
        raise ValueError("Anchor must already reproduce the observation")
    h, w = base.shape[:2]
    if side == 1:
        return prior.copy(), np.zeros((h, w), bool), np.zeros(obs.shape[:2], np.int32)

    local, high = _rank_edges(east, south, h, w, side)
    rows = camera.blocks(base).reshape(-1, 3, side**2).astype(np.int16)
    lower, upper = [t.reshape(-1, 3) for t in camera.bounds(obs)]
    first = np.zeros_like(high)
    last = high
    while np.any(first < last):
        middle = (first + last + 1) // 2
        selected = local < middle[:, None]
        count, lo, hi = _block_intervals(rows, selected, lower, upper, shift_limit, neutral)
        feasible = (count[:, 0] <= int(maximum_fraction*side**2)) & np.all(lo <= hi, axis=1)
        first = np.where(feasible, middle, first)
        last = np.where(feasible, last, middle-1)

    chosen = local < first[:, None]
    guard = chosen.reshape(h//side, w//side, side, side).transpose(0, 2, 1, 3).reshape(h, w)
    if not guard.any():
        return prior.copy(), guard, first.reshape(obs.shape[:2])
    count, lo, hi = _block_intervals(rows, chosen, lower, upper, shift_limit, neutral)
    intended = camera.blocks(prior).reshape(rows.shape).astype(np.int16) - rows
    preferred = intended.sum(axis=2, where=chosen[:, None, :], dtype=np.int64) / np.maximum(count, 1)
    if neutral:
        preferred = preferred.mean(axis=1, keepdims=True)
    amount = np.clip(np.rint(preferred), lo, hi).astype(np.int16)
    if join_boundaries:
        if join_slack is not None:
            lo, hi = np.maximum(lo, amount-join_slack), np.minimum(hi, amount+join_slack)
        amount = _joined_shifts(east, south, guard, side, lo, hi, count, preferred)
    shifts = np.repeat(np.repeat(amount.reshape(h//side, w//side, -1), side, axis=0), side, axis=1)
    prepared = prior.copy()
    prepared[guard] = (base[guard].astype(np.int16) + shifts[guard]).astype(np.uint8)
    result = camera.project_smooth(obs, prepared, preserve=guard)
    return result, guard, first.reshape(obs.shape[:2])

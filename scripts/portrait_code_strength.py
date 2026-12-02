"""Enumerate quantized affine paths through a portrait codebook."""

from numbers import Integral

import numpy as np


def affine_code_path(intercept, direction, start, stop, *, denominator):
    """Return the winning code at each integer step of an affine score path.

    At step t the integer scores are denominator*intercept + t*direction.
    Ties use the smallest index. If both endpoints of a subinterval choose
    the same code, linear score differences certify the entire subinterval.
    """
    a = np.asarray(intercept)
    b = np.asarray(direction)
    if (a.ndim != 2 or a.shape != b.shape or not a.shape[1] or a.dtype.kind != "i"
            or b.dtype.kind != "i" or not all(isinstance(i, Integral) and not isinstance(i, bool)
                                             for i in (start, stop, denominator))
            or start > stop or denominator <= 0):
        raise ValueError("Expected matching signed integer scores and an ordered strength grid")
    start, stop, denominator = map(int, (start, stop, denominator))
    if not a.shape[0]:
        return np.empty((stop-start+1, 0), dtype=np.int64)
    bound = (max(abs(int(a.min())), abs(int(a.max())))*denominator
             + max(abs(int(b.min())), abs(int(b.max())))*max(abs(start), abs(stop)))
    if bound > np.iinfo(np.int64).max:
        raise ValueError("Affine scores exceed the signed int64 range")
    if bound == 0:
        return np.zeros((stop-start+1, len(a)), dtype=np.int64)
    if max(abs(start), abs(stop), denominator) > np.iinfo(np.int64).max:
        raise ValueError("Strength grid exceeds the signed int64 range")

    a = a.astype(np.int64, copy=False)*denominator
    b = b.astype(np.int64, copy=False)
    result = np.empty((stop-start+1, len(a)), dtype=np.int64)

    def winners(step, rows):
        return np.argmax(a[rows] + step*b[rows], axis=1)

    def fill(lo, hi, rows, left, right):
        result[lo-start, rows] = left
        result[hi-start, rows] = right
        if hi-lo <= 1:
            return
        unchanged = left == right
        result[lo-start+1:hi-start, rows[unchanged]] = left[unchanged]
        changed = ~unchanged
        if not changed.any():
            return
        middle = (lo+hi)//2
        active = rows[changed]
        center = winners(middle, active)
        fill(lo, middle, active, left[changed], center)
        fill(middle, hi, active, center, right[changed])

    rows = np.arange(len(a))
    fill(start, stop, rows, winners(start, rows), winners(stop, rows))
    return result

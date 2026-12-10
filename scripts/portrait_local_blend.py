"""Mix RGB8 source pixels exactly and certify a conflict with a uniform mix."""

import numpy as np


def blend_codes(first, second, numerator, denominator):
    """Apply integer pixel weights with an exact round-to-nearest-even operation."""
    weight = np.asarray(numerator)
    if (first.dtype != np.uint8 or second.dtype != np.uint8 or first.shape != second.shape
            or weight.dtype.kind not in "iu" or not isinstance(denominator, int)
            or not 1 <= denominator <= (1 << 30)
            or np.any((weight < 0) | (weight > denominator))):
        raise ValueError("Expected compatible RGB8 values and bounded integer weights")
    weight = np.int64(weight)
    total = (denominator - weight)*np.int64(first) + weight*np.int64(second)
    floor, extra = np.divmod(total, denominator)
    return np.uint8(floor + ((2*extra > denominator) | ((2*extra == denominator) & (floor % 2 != 0))))


def global_blend_conflict(first, second, candidate):
    """Return two channel offsets that require disjoint real blend intervals.

    The inequalities include both rounding endpoints, so a conflict is valid
    even without using the tie rule. None leaves the uniform weight unresolved.
    """
    if (any(array.dtype != np.uint8 or array.shape != first.shape for array in (first, second, candidate))
            or np.any((candidate < np.minimum(first,second)) | (candidate > np.maximum(first,second)))):
        raise ValueError("Expected the candidate to lie between the corresponding endpoints")
    change = np.int64(second).ravel() - np.int64(first).ravel()
    sites = np.flatnonzero(change)
    if not len(sites):
        return None
    relative = (np.int64(candidate).ravel()[sites] - np.int64(first).ravel()[sites]) * np.sign(change[sites])
    denominator = 2*np.abs(change[sites])
    lower, upper = 2*relative-1, 2*relative+1
    high_start = np.argmax(lower/denominator)
    low_end = np.argmin(upper/denominator)
    if lower[high_start]*denominator[low_end] > upper[low_end]*denominator[high_start]:
        return int(sites[high_start]), int(sites[low_end])
    return None

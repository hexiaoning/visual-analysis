"""Evaluate a finite-neighborhood appearance bound where pixels can differ."""

from numbers import Integral

import numpy as np


def local_interval_bound(reference, lower, upper, radius, evaluate):
    """Return a conservative error map for a finite-support pixel comparison.

    The evaluator must depend on offsets at most `radius` along either axis.
    Cropping must preserve the evaluator's boundary rule at every retained
    output location. Comparing identical neighborhoods must have zero error.
    The evaluator may return a positive numerical guard at such locations.
    """
    shape = reference.shape
    if (reference.dtype != np.uint8 or lower.dtype != np.uint8 or upper.dtype != np.uint8
            or len(shape) != 3 or shape[2] != 3 or not reference.size
            or lower.shape != shape or upper.shape != shape
            or isinstance(radius, bool) or not isinstance(radius, Integral) or radius < 0
            or np.any(lower > upper)):
        raise ValueError("Expected ordered uint8 RGB bounds and a nonnegative filter radius")
    radius = int(radius)

    changed = np.any((lower != reference) | (upper != reference), axis=2)
    rows = np.flatnonzero(np.any(changed, axis=1))
    if not len(rows):
        return np.zeros(shape[:2], dtype=np.float64)
    columns = np.flatnonzero(np.any(changed, axis=0))
    starts = [max(0, int(i[0]) - radius) for i in (rows, columns)]
    stops = [min(n, int(i[-1]) + radius + 1) for n, i in zip(shape[:2], (rows, columns), strict=True)]
    if starts == [0, 0] and stops == list(shape[:2]):
        return evaluate(reference, lower, upper)

    # A second margin supplies every filter tap for the affected output.
    origins = [max(0, start - radius) for start in starts]
    limits = [min(n, stop + radius) for n, stop in zip(shape[:2], stops, strict=True)]
    region = tuple(slice(a, b) for a, b in zip(origins, limits, strict=True))
    source = tuple(slice(a-o, b-o) for a, b, o in zip(starts, stops, origins, strict=True))
    target = tuple(slice(a, b) for a, b in zip(starts, stops, strict=True))
    values = evaluate(reference[region], lower[region], upper[region])
    result = np.zeros(shape[:2], dtype=values.dtype)
    result[target] = values[source]
    return result

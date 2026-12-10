"""Enumerate every RGB8 raster on a line segment using exact rounding events."""

from collections import defaultdict
from fractions import Fraction

import numpy as np


def rounded_source_path(start, displacement, units_per_code):
    """Yield distinct rasters and rational parameters in the closed unit interval.

    The continuous path is start + t * displacement / units_per_code.
    Mixed parity at simultaneous half-code boundaries can produce a raster
    that occurs only at the boundary. Endpoints are included in the domain.
    """
    start = np.asarray(start)
    displacement = np.asarray(displacement)
    if (not start.size or start.dtype != np.uint8 or displacement.shape != start.shape
            or displacement.dtype.kind != "i" or not isinstance(units_per_code, int)
            or not 0 < units_per_code <= np.iinfo(np.int64).max // 255):
        raise ValueError("Expected RGB8 source and aligned signed fixed-point displacement")
    change = displacement.astype(np.int64).ravel()
    codes = start.ravel().astype(np.int64)
    if np.any(change < -codes * units_per_code) or np.any(change > (255 - codes) * units_per_code):
        raise ValueError("The continuous endpoint is outside the RGB8 gamut")

    events = defaultdict(list)
    for index in np.flatnonzero(change):
        magnitude = abs(int(change[index]))
        last_crossing = 2 * magnitude // units_per_code
        for crossing in range(1, last_crossing + 1, 2):
            parameter = Fraction(crossing * units_per_code, 2 * magnitude)
            events[parameter].append(index)

    yield Fraction(0), start.copy()
    boundaries = sorted(events)
    direction = np.sign(change)
    for index, parameter in enumerate(boundaries):
        channels = np.asarray(events[parameter], dtype=np.intp)
        before = codes[channels]
        odd = before % 2 == 1
        advance = direction[channels]
        if np.any(odd):
            codes[channels[odd]] += advance[odd]
            yield parameter, codes.reshape(start.shape).astype(np.uint8)
        if parameter == 1:
            break
        if np.any(~odd):
            codes[channels[~odd]] += advance[~odd]
            following = boundaries[index + 1] if index + 1 < len(boundaries) else Fraction(1)
            inside = (parameter + following) / 2
            yield inside, codes.reshape(start.shape).astype(np.uint8)


def grouped_rounded_source_path(start, end):
    """Return channel groups and a compact sequence of signed RGB8 changes.

    On an integer-endpoint segment, channels with the same displacement and
    the same starting parity round by the same amount at every parameter,
    including ties. The returned array labels each changing channel with the
    index of its offset in the sequence. A label of -1 marks unchanged pixels.
    """
    start, end = np.asarray(start), np.asarray(end)
    if not start.size or start.dtype != np.uint8 or end.dtype != np.uint8 or start.shape != end.shape:
        raise ValueError("Expected two nonempty RGB8 endpoints of matching shape")
    initial = start.ravel()
    displacement = end.ravel().astype(np.int16) - initial
    changed = np.flatnonzero(displacement)
    groups = np.full(initial.shape, -1, dtype=np.intp)
    # Encode displacement and starting parity together. The shift keeps the
    # identifier nonnegative without changing equality between channels.
    keys = 2 * (255 + displacement[changed]) + (initial[changed] % 2)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    groups[changed] = inverse
    representatives = changed[first]
    first_codes = initial[representatives]

    def sequence():
        if not first_codes.size:
            yield Fraction(0), np.empty(0, dtype=np.int16)
            return
        for t, codes in rounded_source_path(first_codes, displacement[representatives], 1):
            yield t, codes.astype(np.int16) - first_codes

    return groups.reshape(start.shape), sequence()

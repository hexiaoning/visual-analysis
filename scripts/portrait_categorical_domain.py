"""Index categorical source rasters using an integer interval sensor model.

An address selects one signed raster offset per group. The camera has already
been applied to the center and the offsets, so its response is their sum. A
per-sample interval bounds the true response of every in-gamut source. A
two-bit address uses 0 for excluded, 1 for certified and 2 for unresolved.
"""

from math import isqrt, prod

import numpy as np


def _magnitude(base, groups):
    return int(np.abs(base).max()) + sum(int(np.abs(group).max()) for group in groups)


def _envelope(base, groups):
    low = base.copy()
    high = base.copy()
    for group in groups:
        low += group.min(axis=0)
        high += group.max(axis=0)
    return low, high


def _values(base, groups, digits, sites):
    values = np.broadcast_to(base[sites], (len(digits[0]), len(sites))).copy()
    for group, digit in zip(groups, digits, strict=True):
        values += group[digit[:, None], sites]
    return values


def _squared(values):
    integers = values.astype(object)
    return int(integers @ integers)


def _ceil_sqrt(value):
    return isqrt(value - 1) + 1 if value else 0


def _gram(residual, responses):
    # Bound the sum of the absolute values of all quadratic terms, including
    # the cross-terms and the downward rounding of negative coefficients.
    room = isqrt(np.iinfo(np.int64).max // residual.size)
    roundoff = len(responses) + 1
    if room <= roundoff:
        raise ValueError("Too many choices for 64-bit quadratic accumulation")
    magnitude = _magnitude(residual, responses)
    divisor = max(1, (magnitude + room - roundoff - 1) // (room - roundoff))
    center = residual // divisor
    columns = tuple(group // divisor for group in responses)
    constant = int(center @ center)
    single = tuple(np.einsum("ij,ij->i", group, group) + 2 * (group @ center) for group in columns)
    cross = tuple((i, j, 2 * (left @ right.T)) for i, left in enumerate(columns)
                  for j, right in enumerate(columns[:i]))
    return divisor, constant, single, cross


def _exact_state(values, error, peak, energy):
    lower = np.maximum(np.abs(values) - error, 0)
    if lower.max() > peak or _squared(lower) > energy:
        return 0
    upper = np.abs(values) + error
    return 1 if upper.max() <= peak and _squared(upper) <= energy else 2


def classify(center, offsets, residual, responses, error, peak, energy, *, batch=2048):
    """Classify every address in C-order with exact integer inequalities.

    Input arrays contain flattened signed int64 source codes and sensor
    numerators. Every group contains at least one row. Peak and energy are
    inclusive integer budgets, with energy in squared numerator units.
    """
    offsets, responses = tuple(offsets), tuple(responses)
    radices = tuple(len(group) for group in offsets)
    if (center.ndim != 1 or not center.size or residual.ndim != 1 or not residual.size
            or error.shape != residual.shape or not radices or min(radices) < 1
            or len(responses) != len(radices) or peak < 0 or energy < 0 or batch < 1):
        raise ValueError("Invalid categorical sensor domain")
    for base, groups in ((center, offsets), (residual, responses), (error, ())):
        if (base.dtype != np.int64 or any(group.dtype != np.int64 for group in groups)
                or any(group.shape != (size, base.size) for group, size in zip(groups, radices))
                or any(np.any((row <= -(1 << 61)) | (row >= (1 << 61))) for row in (base, *groups))
                or _magnitude(base, groups) >= (1 << 61)):
            raise ValueError("Expected bounded flattened int64 rasters")
    if np.any(error < 0) or peak >= (1 << 62):
        raise ValueError("Invalid sensor interval or peak cap")

    source_min, source_max = _envelope(center, offsets)
    sensor_min, sensor_max = _envelope(residual, responses)
    count = prod(radices)
    result = np.zeros(count, np.uint8)
    if (np.any((source_min > 255) | (source_max < 0))
            or np.any((sensor_min - error > peak) | (sensor_max + error < -peak))):
        return result
    gamut_sites = np.flatnonzero((source_min < 0) | (source_max > 255))
    # Values of the other groups are in their suffix envelopes even when this
    # group is fixed. Eliminate choices which cannot return to gamut.
    choices = tuple(np.all((source_min - group.min(axis=0) + group <= 255)
                           & (source_max - group.max(axis=0) + group >= 0), axis=1)
                    for group in offsets)
    peak_sites = np.flatnonzero((sensor_min - error < -peak) | (sensor_max + error > peak))
    step, constant, unary, pair = _gram(residual, responses)
    uncertainty = _ceil_sqrt(_squared(error + (len(radices) + 1) * (step - 1)))
    margin = isqrt(energy) - uncertainty
    # Negative margin means no quick acceptance, even for zero Gram energy.
    accept = (margin * margin) // (step * step) if margin >= 0 else -1
    exclude = ((_ceil_sqrt(energy) + uncertainty) ** 2) // (step * step)
    all_sites = np.arange(residual.size, dtype=np.intp)
    # Bound the largest temporary address-by-site buffer for large rasters.
    batch = min(batch, max(1, (1 << 20) // max(len(gamut_sites), len(peak_sites), 1)))
    for start in range(0, count, batch):
        stop = min(start + batch, count)
        digits = np.unravel_index(np.arange(start, stop), radices)
        chosen = np.flatnonzero(np.logical_and.reduce([group[digit] for group, digit in zip(choices, digits, strict=True)]))
        if not len(chosen):
            continue
        digits = tuple(digit[chosen] for digit in digits)
        gamut = _values(center, offsets, digits, gamut_sites)
        valid = np.flatnonzero(np.all((gamut >= 0) & (gamut <= 255), axis=1))
        if not len(valid):
            continue
        digits = tuple(digit[valid] for digit in digits)
        addresses = start + chosen[valid]
        norms = np.full(len(valid), constant, np.int64)
        for term, digit in zip(unary, digits, strict=True):
            norms += term[digit]
        for i, j, term in pair:
            norms += term[digits[i], digits[j]]
        peaks = np.abs(_values(residual, responses, digits, peak_sites))
        definite = np.all(peaks + error[peak_sites] <= peak, axis=1)
        possible = np.all(peaks - error[peak_sites] <= peak, axis=1) & (norms <= exclude)
        accepted = possible & definite & (norms <= accept)
        result[addresses[accepted]] = 1
        for j in np.flatnonzero(possible & ~accepted):
            address = tuple(group[j:j + 1] for group in digits)
            values = _values(residual, responses, address, all_sites)[0]
            result[addresses[j]] = _exact_state(values, error, peak, energy)
    return result


def pack_states(states):
    """Pack four two-bit states per byte in address order."""
    if states.ndim != 1 or states.dtype != np.uint8 or np.any(states > 2):
        raise ValueError("Expected one-dimensional two-bit address states")
    pad = (-len(states)) % 4
    digits = np.pad(states, (0, pad)).reshape(-1, 4)
    return np.bitwise_or.reduce(digits << np.uint8([0, 2, 4, 6]), axis=1).tobytes()

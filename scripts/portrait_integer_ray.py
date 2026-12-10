"""Index an RGB8 source ray under positive spatial sensor bounds."""

import numpy as np


def _upper_step(intercept, slope, limit):
    increasing = slope > 0
    if np.any(increasing):
        return int(((limit - intercept[increasing]) // slope[increasing]).min())
    return 255


def _energy(lower, upper):
    worst = np.maximum(np.abs(lower), np.abs(upper)).ravel().astype(object)
    return int(worst @ worst)


def certified_interval(center, direction, lower, upper, lower_slope, upper_slope, peak, energy):
    """Return inclusive integer steps for a calibrated interval camera.

    The lower and upper responses are computed by applying positive lower and
    upper camera matrices to the same in-gamut source. The supplied slopes are
    the responses of those matrices to the signed source direction. Step zero
    must already be within the stated color, peak and squared-energy bounds.
    """
    arrays = (center, direction, lower, upper, lower_slope, upper_slope)
    if (any(a.dtype != np.int64 for a in arrays) or not center.size
            or center.shape != direction.shape or not lower.size
            or any(a.shape != lower.shape for a in (upper, lower_slope, upper_slope))
            or not np.any(direction) or peak < 0 or energy < 0
            or np.any(center < 0) or np.any(center > 255) or np.any(lower > upper)
            or np.any((direction < -255) | (direction > 255))
            or peak >= 1 << 61
            or any(np.any((a < -(1 << 53)) | (a > 1 << 53)) for a in arrays[2:])):
        raise ValueError("Expected a nonzero source direction and bounded integer sensor data")
    if np.any(lower < -peak) or np.any(upper > peak) or _energy(lower, upper) > energy:
        raise ValueError("The source center does not meet the camera bounds")

    def extent(sign):
        dx = sign * direction
        lo = sign * lower_slope
        hi = sign * upper_slope
        bound = min(_upper_step(center, dx, 255), _upper_step(-center, -dx, 0),
                    _upper_step(upper, hi, peak), _upper_step(-lower, -lo, peak))
        # The squared maximum of the two absolute affine residuals is convex.
        # Since zero is accepted, positive integer membership is a prefix.
        left, right = 0, bound + 1
        while left + 1 < right:
            k = (left + right) // 2
            if _energy(lower + k * lo, upper + k * hi) <= energy:
                left = k
            else:
                right = k
        if np.any(lower + left * lo > upper + left * hi):
            raise ValueError("Supplied sensor intervals inverted along the source direction")
        return left

    return -extent(-1), extent(1)

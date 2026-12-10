"""Find RGB8 preimage proposals while preserving designated source pixels."""

import numpy as np


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def _sensor_projection(values, peak, rms):
    clipped = np.clip(values, -peak, peak)
    if _rms(clipped) <= rms:
        return clipped
    left, right = 0.0, 1.0
    for _ in range(16):
        middle = (left + right) * 0.5
        candidate = np.clip(np.float32(middle) * values, -peak, peak)
        if _rms(candidate) <= rms:
            left = middle
        else:
            right = middle
    return np.clip(np.float32(left) * values, -peak, peak)


def propose(guess, observed, mobility, forward, adjoint, norm_squared, *, peak, rms, steps=40, limits=None):
    """Return an RGB8 proposal or None, without changing immobilized codes.

    ``guess`` and ``observed`` are RGB8 arrays. The optical operators accept
    images normalized to 0–1 and must be adjoints. ``norm_squared`` is an upper
    bound on their squared operator norm. The support mask may taper correction
    between movable and immobilized pixels. Optional RGB8 lower and upper
    arrays bound movement at each source pixel. A separate exact sensor replay
    is required before accepting any floating-point proposal.
    """
    if (guess.dtype != np.uint8 or observed.dtype != np.uint8 or not guess.size
            or guess.shape != observed.shape or not np.isfinite(norm_squared) or norm_squared <= 0
            or not 0 < rms <= peak or steps < 0):
        raise ValueError("Expected compatible RGB8 images and positive sensor bounds")
    weight = np.broadcast_to(np.asarray(mobility, np.float32), guess.shape)
    if np.any(~np.isfinite(weight)) or np.any((weight < 0) | (weight > 1)):
        raise ValueError("Source mobility must be between zero and one")
    if limits is None:
        lower, upper = 0.0, 1.0
    else:
        lo, hi = limits
        if (any(a.shape != guess.shape or a.dtype != np.uint8 for a in (lo, hi))
                or np.any((guess < lo) | (guess > hi))):
            raise ValueError("RGB8 source limits must contain the initial proposal")
        lower, upper = (np.float32(a) / 255.0 for a in (lo, hi))
    source = np.float32(guess) / 255.0
    goal = np.float32(observed) / 255.0
    free = weight > 0
    inner_peak = max(peak * 0.75, peak - 0.0016)
    inner_rms = max(rms * 0.8, rms - 0.00035)
    step_size = np.float32(0.99 / norm_squared)
    current = extrapolated = source
    momentum = 1.0
    for turn in range(steps + 1):
        if turn % 4 == 0 or turn == steps:
            pixels = np.uint8(np.rint(255.0 * current))
            residual = forward(np.float32(pixels) / 255.0) - goal
            if np.max(np.abs(residual)) <= peak and _rms(residual) <= rms:
                if not np.array_equal(pixels[~free], guess[~free]):
                    raise ArithmeticError("Projection changed a pinned pixel")
                if limits is not None and np.any((pixels < lo) | (pixels > hi)):
                    raise ArithmeticError("Projection exceeded an RGB8 source limit")
                return pixels
        if turn == steps:
            break
        residual = forward(extrapolated) - goal
        excess = residual - _sensor_projection(residual, inner_peak, inner_rms)
        new = np.clip(extrapolated - step_size * weight * adjoint(excess), lower, upper)
        new = np.where(free, new, source)
        factor = (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)) * 0.5
        extrapolated = new + np.float32((momentum - 1.0) / factor) * (new - current)
        current, momentum = new, factor
    return None

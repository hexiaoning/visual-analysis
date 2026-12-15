"""Correct the joint exposure of two predictions before varying their separation."""
import numpy as np


def _solve(lens, residual, ridge, iterations):
    """Conjugate gradients for (H*H + ridge I) d = H* residual."""
    r = lens.adjoint(residual)
    direction = r.copy()
    delta = np.zeros_like(r)
    norm = np.sum(r*r, dtype=np.float64)
    initial = norm
    for _ in range(iterations):
        if norm <= max(1.e-15, 1.e-10*initial):
            break
        response = lens.adjoint(lens.forward(direction)) + ridge*direction
        denom = np.sum(direction*response, dtype=np.float64)
        if not np.isfinite(denom) or denom <= 0.:
            raise ArithmeticError("Invalid camera or adjoint")
        step = float(norm/denom)
        delta += step*direction
        r -= step*response
        next_norm = np.sum(r*r, dtype=np.float64)
        direction = r + float(next_norm/norm)*direction
        norm = next_norm
    return delta


def midpoint_terms(raw, pair, lens, *, ridge=.003, deadband=.5, steps=24):
    """Estimate midpoint correction and the poorly measured half-gap, in code values."""
    if (raw.dtype != np.uint8 or raw.ndim != 3 or not raw.size or raw.shape[-1] != 3
            or pair.shape != (2, *raw.shape) or not np.isfinite(pair).all()
            or not np.isfinite([ridge, deadband]).all() or ridge <= 0 or not 0 <= deadband <= .5
            or not isinstance(steps, int) or steps <= 0):
        raise ValueError("Expected RGB8 observation, finite aligned pair and valid solver parameters")
    first, second = np.asarray(pair, dtype=np.float32)
    center = .5*(first+second)
    gap = .5*(second-first)
    residual = raw-lens.forward(center)
    correction = _solve(lens, residual-np.clip(residual, -deadband, deadband), ridge, steps)
    weak = gap-_solve(lens, lens.forward(gap), .01, steps)
    return center, gap, correction, weak


def proposals(raw, pair, lens, mask):
    """Yield floating-point hypotheses requiring independent camera verification."""
    if (mask.shape != (*raw.shape[:2], 1) or not np.isfinite(mask).all()
            or mask.min() < 0. or mask.max() > 1.):
        raise ValueError("Expected aligned unit weights")
    for ridge, band in ((.003, .5), (.003, 0.), (.0003, .25)):
        center, gap, change, weak = midpoint_terms(raw, pair, lens, ridge=ridge, deadband=band)
        for amount in (.5, 1., 1.5):
            corrected = center + amount*change
            for sign in (-1., 1.):
                tag = f'{ridge}/{band}/{amount}/{sign}'
                yield tag + '/pair', corrected + sign*gap
                yield tag + '/weak', corrected + sign*(gap+weak)
                yield tag + '/outside', corrected + sign*(gap+2.*(1.-mask)*weak)
            yield f'{ridge}/{band}/{amount}/center', corrected

"""Explore motion length and isotropic defocus while preserving blur scale."""

import numpy as np
from scipy.stats import qmc


def matched_length(length, sigma, replacement):
    """Match the covariance trace of a uniform line convolved with a Gaussian."""
    length, sigma, replacement = np.broadcast_arrays(
        *[np.asarray(v, np.float64) for v in (length, sigma, replacement)])
    square = length**2+24.*(sigma**2-replacement**2)
    if (not np.isfinite(square).all() or np.any(length <= 0.) or np.any(sigma < 0.)
            or np.any(replacement < 0.) or np.any(square <= 0.)):
        raise ValueError("Invalid or infeasible motion and defocus combination")
    return np.sqrt(square)


def shutter_variants(fitted):
    """Explore coupled, independent and partially shared corner blur changes.

    Treat line angles modulo 180 degrees. This matches a continuous optical
    approximation only. Each discrete PSF still needs an independent replay.
    """
    p = np.asarray(fitted, dtype=np.float64)
    if (p.ndim != 3 or not len(p) or p.shape[1:] != (4, 3)
            or not np.isfinite(p).all() or np.any(p[:, :, 0] <= 0.)
            or np.any(p[:, :, 2] < 0.)):
        raise ValueError("Expected a series of four fitted motion shutters")
    vector = np.mean(np.exp(2j*np.deg2rad(p[:, :, 1])), axis=0)
    if np.any(np.abs(vector) < 1.e-7):
        raise ValueError("No common motion axis")
    angle = .5*np.rad2deg(np.angle(vector))
    anchor = np.sqrt(np.mean(p[:, :, 0]**2+24.*p[:, :, 2]**2, axis=0))
    if np.any(anchor <= np.sqrt(24.)*.53):
        raise ValueError("Motion too short for this lens range")

    def trial(sigma, turn, zoom):
        motion = matched_length(anchor, 0., sigma)
        return np.column_stack((motion*zoom, (angle+turn) % 180., np.broadcast_to(sigma, (4,))))

    for sigma in (.31, .36, .415, .47, .52):
        for zoom in (.94, 1., 1.06):
            yield trial(sigma, 0., zoom)
    for z in 2.*qmc.Sobol(11, scramble=True, seed=399).random_base2(6)-1.:
        turn = 3.*z[:4]+1.5*z[8]
        sigma = .415+.075*z[4:8]+.04*z[9]
        yield trial(sigma, turn, 1.+.075*z[10])

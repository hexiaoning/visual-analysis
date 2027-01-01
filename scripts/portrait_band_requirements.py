"""Necessary band changes for the paired portrait texture gate (evaluation only)."""
import numpy as np


def requirements(score, ratio, threshold, tolerance=1.6):
    """Return least relative RMS edit and whether positive gain alone suffices.

    Treat the target as a unit vector and discard pixel, inter-band and sampling
    constraints. For norm r the parallel component must be >= k*(1+r*r)/2.
    This is a ball around target/k intersected with a spherical shell. The
    closest point is either on the ball projection or a shell boundary.
    Inputs use concordance and RMS ratio without numerical regularization.
    """
    score, ratio = np.broadcast_arrays(np.asarray(score, float), np.asarray(ratio, float))
    if (not 0 < threshold <= 1 or not 1 <= tolerance < np.inf
            or not np.isfinite([score, ratio]).all() or np.any(ratio < 0)):
        raise ValueError("Expected finite scores, nonnegative norms and valid gate")
    parallel = .5*score*(1+ratio**2)
    if np.any(abs(parallel) > ratio+1.e-5):
        raise ValueError("Concordance exceeds the Cauchy bound")
    parallel = np.clip(parallel, -ratio, ratio)
    perp = np.sqrt(np.maximum(0., ratio**2-parallel**2))
    center = 1./threshold
    radius = np.sqrt(center**2-1.)
    offset = np.hypot(parallel-center, perp)
    scale = np.minimum(1., radius/np.maximum(offset, 1.e-30))
    projected_norm = np.hypot(center+(parallel-center)*scale, perp*scale)
    lo, hi = 1./tolerance, tolerance
    best = np.where((projected_norm >= lo) & (projected_norm <= hi),
                    np.maximum(0., offset-radius), np.inf)
    for r in (lo, hi):
        floor = .5*threshold*(1+r*r)
        if floor > r:
            continue
        along = np.maximum(floor, r*parallel/np.maximum(ratio, 1.e-30))
        away = np.sqrt(np.maximum(0., r*r-along**2))
        best = np.minimum(best, np.hypot(parallel-along, perp-away))
    return best, (ratio > 0) & (parallel >= threshold*ratio)

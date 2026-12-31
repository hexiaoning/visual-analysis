"""Reference-only texture checks, never part of single-image inference."""
import numpy as np


def detail_gate(scores, energy, *, tolerance=1.6, high=.20, middle=.35):
    c, e = (np.asarray(x, dtype=float) for x in (scores, energy))
    if (c.shape != e.shape or c.ndim < 2 or c.shape[0] != 3
            or not np.isfinite(c).all() or not np.isfinite(e).all()
            or (e < 0).any() or not np.isfinite(tolerance) or tolerance < 1
            or not 0 <= high <= 1 or not 0 <= middle <= 1):
        raise ValueError("Expected three aligned finite bands and valid thresholds")
    strength = ((e[:2] >= 1/tolerance) & (e[:2] <= tolerance)).all(0)
    return strength & (c[0] >= high) & (c[1] >= middle)


def joint_hits(appearance, scores, energy, **kwargs):
    keep = detail_gate(scores, energy, **kwargs)
    hit = np.asarray(appearance)
    if hit.shape != keep.shape or hit.dtype != bool:
        raise ValueError("Expected one boolean match per candidate and reference")
    return keep & hit

"""Constrain a generated layout by the joint variation of independent restorers."""

import numpy as np

from portrait_latent_blend import fit_latent_blend


REGIONS = tuple(np.arange(start, end) for start, end in
                ((0, 33), (51, 60), (60, 68), (68, 76), (76, 96)))
LANDMARKS = np.concatenate(REGIONS)
WEIGHTS = np.concatenate([np.full(len(region), (len(REGIONS) * len(region)) ** -.5)
                          for region in REGIONS])[:, None]


def landmark_envelope_targets(draft, estimates, *, tolerance=2.):
    """Return fixed-center and nearest-envelope points with a free RMS margin."""
    source = np.asarray(draft, dtype=np.float64)
    candidates = np.asarray(estimates, dtype=np.float64)
    if (source.shape != (98, 2) or candidates.ndim != 3 or candidates.shape[1:] != source.shape
            or not 1 <= len(candidates) <= 8 or not np.isfinite(source).all()
            or not np.isfinite(candidates).all() or not np.isfinite(tolerance) or tolerance < 0.):
        raise ValueError("Expected one draft and up to eight finite 98-point estimates")

    endpoints = candidates[:, LANDMARKS]
    query = source[LANDMARKS]
    motion = endpoints - query
    descriptors = (motion * WEIGHTS).reshape(len(endpoints), -1)
    coefficients = fit_latent_blend(descriptors, np.zeros(descriptors.shape[1]))
    delta = np.einsum("k,kij->ij", coefficients, motion)
    distance = float(np.linalg.norm(delta * WEIGHTS))
    center, envelope = source.copy(), source.copy()
    center[LANDMARKS] = endpoints.mean(axis=0)
    if distance > tolerance:
        envelope[LANDMARKS] += delta * (1. - tolerance / distance)
    return center, envelope, distance

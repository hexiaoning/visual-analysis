"""Route changes to portrait code scores through separate spatial supports."""

import numpy as np


def routed_portrait_logits(original, neutral, part_scores, weights, *, strength=.88):
    """Share the neutral preprocessing response and route each change from it.

    Each row in the input scores is one spatial position. Each part has one
    score array and one support weight per position. Supported weights may
    overlap, but their sum must stay in [0, 1]. Exactly zero support preserves
    the original scores.
    """
    raw = np.asarray(original, dtype=np.float32)
    base = np.asarray(neutral, dtype=np.float32)
    regions = np.asarray(part_scores, dtype=np.float32)
    support = np.asarray(weights, dtype=np.float32)
    if (raw.ndim != 2 or not raw.size or base.shape != raw.shape
            or regions.ndim != 3 or not len(regions) or regions.shape[1:] != raw.shape
            or support.shape != regions.shape[:2]
            or not all(np.isfinite(a).all() for a in (raw, base, regions, support))
            or np.any(support < 0.) or np.any(support.sum(axis=0) > 1. + 1.e-6)
            or not np.isfinite(strength) or not 0. <= strength <= 1.):
        raise ValueError("Expected finite code scores with one unit-bounded support total per position")

    total = support.sum(axis=0)
    correction = (base - raw) * total[:, None]
    correction += np.einsum("ptk,pt->tk", regions - base, support)
    return raw + np.float32(strength) * correction

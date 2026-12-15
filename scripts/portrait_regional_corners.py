"""Regional signed portrait proposals for the blur-only offline evaluation."""

import numpy as np


def regional_corners(basis, masks, count=4):
    """Rank antipodal sign pairs by local energy without storing any portraits.

    Uses integer-rounded pair interactions. The ordering is exact for this
    surrogate on the binary corners only. Replay must be checked separately.
    """
    if (basis.ndim != 4 or basis.dtype != np.int8 or basis.shape[-1] != 3
            or not 1 <= len(basis) <= 16 or not isinstance(count, int) or count < 1):
        raise ValueError("Expected 1 to 16 signed RGB directions and a positive count")
    order = np.arange(len(basis) - 1, -1, -1)
    indices = np.arange(1 << (len(basis) - 1))
    corners = 2 * ((indices[:, None] >> order) & 1) - 1
    emitted = set()
    for name, weights in masks.items():
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim == 2:
            weights = weights[..., None]
        if (weights.shape != basis.shape[1:3] + (1,) or not np.isfinite(weights).all()
                or weights.min() < 0 or weights.max() > 1):
            raise ValueError("Invalid regional weights")
        local = (basis * weights).reshape(len(basis), -1)
        gram = np.rint(local @ local.T).astype(np.int64)
        energy = ((corners @ gram) * corners).sum(axis=1)
        for index in np.argsort(-energy, kind="stable")[:count]:
            if int(index) in emitted:
                continue
            emitted.add(int(index))
            for sign in (1, -1):
                yield name, sign * corners[index], int(energy[index])

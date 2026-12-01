"""Select representatives of a finite portrait bank in Euclidean embedding space."""

from numbers import Integral

import numpy as np


def embedding_cover(embeddings, budget, start=0, radius=0.0):
    """Return farthest-first indices and worst bank distance after each addition.

    The radius is measured over this bank, and all centres are drawn from it.
    If another centre is required, the current centres plus the farthest member
    are mutually separated by at least the current radius. Hence half that
    radius lower-bounds the optimal radius at the current budget.
    """
    points = np.asarray(embeddings, dtype=np.float64)
    if (points.ndim != 2 or not all(points.shape) or not np.isfinite(points).all()
            or not np.allclose(np.linalg.norm(points, axis=1), 1., atol=1e-5, rtol=0.)):
        raise ValueError("Expected a nonempty matrix of unit-length portrait embeddings")
    if (isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1
            or isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start < len(points)):
        raise ValueError("Expected a positive budget and a valid starting index")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Expected a finite nonnegative radius")

    nearest = np.full(len(points), np.inf)
    selected, radii = [], []
    center = int(start)
    for _ in range(min(budget, len(points))):
        delta = points - points[center]
        squared = np.einsum("ij,ij->i", delta, delta)
        np.minimum(nearest, squared, out=nearest)
        selected.append(center)
        center = int(np.argmax(nearest))
        measured = float(np.sqrt(nearest[center]))
        radii.append(measured)
        if measured <= radius:
            break
    return selected, radii

"""Choose appearance representatives from plausible generator anchors."""

from numbers import Integral

import numpy as np

from portrait_embedding_cover import weighted_facility_cover


def choose_appearance_anchors(embeddings, costs, budget, *, width, relevance):
    """Represent plausible anchor appearances while retaining the nearest anchor.

    Each row is available for selection. Costs are lower for captures closer
    to the blurred input and must already be put on a common scale.
    """
    points = np.asarray(embeddings, dtype=np.float64)
    distance = np.asarray(costs, dtype=np.float64)
    if (points.ndim != 2 or not all(points.shape) or not np.isfinite(points).all()
            or not np.allclose(np.linalg.norm(points, axis=1), 1., atol=1.e-5, rtol=0.)
            or distance.shape != (len(points),) or not np.isfinite(distance).all() or np.any(distance < 0.)
            or not np.isfinite(width) or width <= 0. or not np.isfinite(relevance) or not 0. <= relevance <= 1.):
        raise ValueError("Expected unit embeddings, finite nonnegative costs, and valid weighting parameters")
    likelihood = np.exp(-(distance - distance.min()) / width)
    affinity = np.clip((points @ points.T - .20) / .80, 0., 1.)
    representative_weight = 1. - relevance * (1. - likelihood)
    return weighted_facility_cover(affinity * representative_weight[:, None], .05 + likelihood, budget,
                                   initial=(int(np.argmin(distance)),))


def visible_style_axes(appearance_slope, rank):
    """Return dominant orthonormal style directions of a learned appearance map."""
    slope = np.asarray(appearance_slope, dtype=np.float64)
    if (slope.ndim != 2 or not all(slope.shape) or not np.isfinite(slope).all()
            or isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= min(slope.shape)):
        raise ValueError("Expected a finite style-to-appearance slope and a valid rank")
    basis, _, _ = np.linalg.svd(slope, full_matrices=False)
    return basis[:, :rank].T


def guard_appearance_motion(motion, axes, *, strength):
    """Reduce motion along appearance-sensitive directions without increasing its norm."""
    movement = np.asarray(motion, dtype=np.float64)
    basis = np.asarray(axes, dtype=np.float64)
    if (movement.ndim != 2 or not all(movement.shape) or not np.isfinite(movement).all()
            or basis.ndim != 2 or not all(basis.shape) or basis.shape[1] != movement.shape[1]
            or not np.isfinite(basis).all() or not np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1.e-5, rtol=0.)
            or not np.isfinite(strength) or not 0. <= strength <= 1.):
        raise ValueError("Expected finite motions, orthonormal axes, and a strength in [0, 1]")
    return movement - strength * ((movement @ basis.T) @ basis)

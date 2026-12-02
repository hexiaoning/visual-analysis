"""Select a gallery portfolio across plausible clear portrait descriptors."""

import numpy as np

from portrait_embedding_cover import weighted_facility_cover


def residual_descriptor_portfolio(gallery, center, structure, residuals, relevance, budget, *,
                                  appearance_weight, strength=.70):
    """Use residuals from independent pairs to diversify a single observation's retrieval."""
    bank, origin, visibility, offsets, weights = (
        np.asarray(item, dtype=np.float32) for item in (gallery, center, structure, residuals, relevance)
    )
    if (bank.ndim != 2 or not all(bank.shape) or origin.shape != (bank.shape[1],)
            or visibility.shape != (len(bank),) or offsets.ndim != 2 or offsets.shape[1] != bank.shape[1]
            or not len(offsets) or weights.shape != (len(offsets),) or np.any(weights < 0.)
            or weights.sum() <= 0. or not all(np.isfinite(v).all() for v in (bank, origin, visibility, offsets, weights))
            or not np.allclose(np.linalg.norm(bank, axis=1), 1., rtol=0., atol=1.e-4)
            or not np.isclose(np.linalg.norm(origin), 1., rtol=0., atol=1.e-4)
            or not 0. <= appearance_weight <= 1. or not 0. <= strength < 1.):
        raise ValueError("Expected unit descriptors, finite retrieval scores, and weighted residuals")

    proposed = origin + strength * offsets
    length = np.linalg.norm(proposed, axis=1, keepdims=True)
    directions = np.divide(proposed, length, out=np.broadcast_to(origin, proposed.shape).copy(), where=length > 1.e-6)
    scenarios = np.concatenate((origin[None], directions))
    scores = (1. - appearance_weight) * visibility[:, None] + appearance_weight * (bank @ scenarios.T)
    order = np.argsort(-scores, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(len(bank))[:, None], axis=0)
    affinity = 1. / (1. + ranks / 8.)**2
    mass = np.r_[.35, .65 * weights / weights.sum()]
    selected, utility = weighted_facility_cover(affinity, mass, budget, initial=(int(order[0, 0]),))
    return selected, utility, order[:, 0]

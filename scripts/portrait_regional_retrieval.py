"""Match independently visible facial regions on the observation grid."""

import numpy as np

from portrait_thumbnail_registration import shape_descriptors, warp_thumbnails


OFFSETS = np.array([
    (0., 0.), (-.5, 0.), (.5, 0.), (0., -.5), (0., .5),
    (-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5),
    (-1., 0.), (1., 0.), (0., -1.), (0., 1.),
], dtype=np.float32)


def regional_inputs(observed, replay, region_weights):
    """Validate and convert brightness rasters and weights shared by the scorers."""
    observed = np.asarray(observed, dtype=np.float32)
    replay = np.asarray(replay, dtype=np.float32)
    masks = np.asarray(region_weights, dtype=np.float32)
    if (observed.ndim != 2 or observed.shape[0] != observed.shape[1] or observed.shape[0] < 3
            or replay.ndim != 3 or replay.shape[1:] != observed.shape or not len(replay)
            or masks.ndim != 3 or masks.shape[1:] != observed.shape or not len(masks)
            or not np.isfinite(observed).all() or not np.isfinite(replay).all()
            or not np.isfinite(masks).all() or masks.min() < 0
            or (masks.sum(axis=(1, 2)) <= 0).any()):
        raise ValueError("Expected same-sized square rasters and nonempty finite region weights")
    return observed, replay, masks


def regional_replay_scores(observed, replay, region_weights):
    """Find the best bounded translation in each region of each replay.

    Regions may overlap and can discount a saturated or otherwise unreliable
    pixel. Returned translations are in pixels of the observation, in x, y order.
    """
    observed, replay, masks = regional_inputs(observed, replay, region_weights)
    anchors = np.stack([shape_descriptors(observed[None], mask)[0] for mask in masks])
    best = np.full((len(replay), len(masks)), -np.inf, np.float32)
    chosen = np.zeros(best.shape, np.intp)
    scale = 16. / len(observed)
    for start in range(0, len(replay), 128):
        portion = slice(start, start + 128)
        for index, (x, y) in enumerate(OFFSETS):
            shifted = warp_thumbnails(replay[portion], (x * scale, y * scale, 0., 1.))
            penalty = .035 * (x*x + y*y)
            for region, (mask, anchor) in enumerate(zip(masks, anchors, strict=True)):
                features = shape_descriptors(shifted, mask)
                score = np.einsum('ij,j->i', features, anchor) - penalty
                stored = best[portion, region]
                improved = score > stored
                stored[improved] = score[improved]
                chosen[portion, region][improved] = index
    return best, OFFSETS[chosen]


def regional_retrieval_priorities(whole, regional, support):
    """Return alternate rankings while keeping a contribution from whole-face fit."""
    whole = np.asarray(whole, dtype=np.float32)
    regional = np.asarray(regional, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    if (whole.ndim != 1 or not len(whole) or regional.shape != (len(whole), 4)
            or support.shape != (4,) or not np.isfinite(whole).all()
            or not np.isfinite(regional).all() or not np.isfinite(support).all()
            or support.min() < 0 or support.sum() <= 0):
        raise ValueError("Expected a whole-face score, four part scores, and positive support")

    supported = np.maximum(support / support.max(), .10)
    pooled = regional @ (supported / supported.sum())
    eyes = regional[:, :2] @ (supported[:2] / supported[:2].sum())
    lower = regional[:, 2:] @ (supported[2:] / supported[2:].sum())
    # Retain hypotheses where the weaker or occluded half of the face disagrees.
    return np.column_stack((whole, .35*whole + .65*pooled,
                            .40*whole + .60*eyes, .40*whole + .60*lower))


def select_regional_evidence(priorities, budget):
    """Interleave the best remaining support from each hypothesis route."""
    priorities = np.asarray(priorities, dtype=np.float32)
    if (priorities.ndim != 2 or not all(priorities.shape) or not np.isfinite(priorities).all()
            or not isinstance(budget, (int, np.integer)) or not 0 < budget <= len(priorities)):
        raise ValueError('Expected finite ranked hypotheses and a budget within the bank size')
    order = np.argsort(-priorities, axis=0, kind='stable')
    selected = {}
    for row in order:
        for route, index in enumerate(row):
            selected.setdefault(int(index), route)
            if len(selected) == budget:
                return selected

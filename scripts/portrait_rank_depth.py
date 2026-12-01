"""Measure and sample distinct gallery appearances across evidence depths."""

from numbers import Integral

import numpy as np

from portrait_embedding_cover import weighted_facility_cover


def rank_depth_bins(orders, cuts):
    """Group a candidate by its best fractional rank and agreement across views."""
    order = np.asarray(orders)
    cuts = np.asarray(cuts, dtype=np.float64)
    if (order.ndim != 2 or not all(order.shape) or order.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(order, axis=0), np.broadcast_to(np.arange(len(order))[:, None], order.shape))
            or cuts.ndim != 1 or not len(cuts) or not np.isfinite(cuts).all()
            or np.any(np.diff(cuts) <= 0.) or cuts[0] <= 0. or cuts[-1] >= 1.):
        raise ValueError('Expected full ranked permutations and increasing interior depth cuts')
    rank = np.empty_like(order, dtype=np.float64)
    grid = (np.arange(len(order), dtype=np.float64) + .5) / len(order)
    np.put_along_axis(rank, order, grid[:, None], axis=0)
    best = rank.min(axis=1)
    depth = np.searchsorted(cuts, best, side='right')
    shared = (rank < cuts[min(1, len(cuts)-1)]).sum(axis=1) >= 2
    return depth, shared, best


def select_rank_depth(orders, affinity, rates, cuts, budget, *, maximum_depth, power=1.,
                      initial=(), members=None):
    """Represent calibrated plausible appearances while reserving the default best."""
    order = np.asarray(orders)
    depth, shared, best = rank_depth_bins(order, cuts)
    ids = np.arange(len(depth)) if members is None else np.asarray(members)
    values = np.asarray(affinity)
    rate = np.asarray(rates, dtype=np.float64)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
            or ids.min() < 0 or ids.max() >= len(depth) or len(np.unique(ids)) != len(ids)
            or isinstance(budget, bool) or not isinstance(budget, Integral) or not 0 < budget <= len(ids)
            or values.shape != (len(ids), len(ids)) or rate.shape != (len(cuts)+1, 2)
            or not np.isfinite(rate).all() or np.any((rate <= 0.) | (rate > 1.))
            or not np.isfinite(maximum_depth) or not 0. < maximum_depth <= 1.
            or not np.isfinite(power) or power < 0.):
        raise ValueError('Expected gallery affinities, positive rate bins and a valid depth limit')
    fixed = tuple(initial) or (int(order[0, 0]),)
    if (len(fixed) > budget or any(isinstance(i, bool) or not isinstance(i, Integral) for i in fixed)
            or len(set(fixed)) != len(fixed) or not np.isin(fixed, ids).all()):
        raise ValueError('Expected distinct, available initial gallery members within the candidate budget')
    positions = np.full(len(depth), -1, dtype=np.intp)
    positions[ids] = np.arange(len(ids))
    fixed = positions[list(fixed)]
    depth, shared, best = depth[ids], shared[ids], best[ids]
    guidance = rate[depth, shared.astype(np.intp)]
    # Stable order also makes a plateau prefer a better-supported alternative.
    plausible = np.flatnonzero(best < maximum_depth)
    plausible = np.union1d(plausible, fixed)
    ordering = np.lexsort((best[plausible], -guidance[plausible]))
    plausible = plausible[ordering]
    if len(plausible) < budget:
        unseen = np.setdiff1d(np.argsort(best, kind='stable'), plausible, assume_unique=True)
        plausible = np.r_[plausible, unseen[:budget-len(plausible)]]
    where = np.empty(len(ids), dtype=np.intp)
    where[plausible] = np.arange(len(plausible))
    weights = guidance[plausible]**power
    rank, utility = weighted_facility_cover(values[np.ix_(plausible, plausible)], weights, budget, initial=where[fixed])
    return ids[plausible[rank]], utility

"""Keep alternatives supported by different visible portrait regions."""

import numpy as np

from portrait_embedding_cover import weighted_facility_cover


def select_visibility_candidates(region_errors, scenarios, mass, budget, *, rank_scale=24.):
    """Choose one shared shortlist across a bank of observation weightings.

    Rows of region_errors are complete portrait proposals. A row of scenarios
    weights their regional errors, with the first row reserved as the default
    view. Errors are ranked per region before mixing so an uncalibrated range
    or a large region cannot dominate the smaller regions by magnitude alone.
    The returned orders retain all proposals for analysis or a larger budget.
    """
    errors = np.asarray(region_errors, dtype=np.float64)
    profiles = np.asarray(scenarios, dtype=np.float64)
    if (errors.ndim != 2 or not all(errors.shape) or not np.isfinite(errors).all() or errors.min() < 0.
            or profiles.ndim != 2 or not len(profiles) or profiles.shape[1] != errors.shape[1]
            or not np.isfinite(profiles).all() or profiles.min() < 0. or np.any(profiles.sum(axis=1) <= 0.)
            or not np.isfinite(rank_scale) or rank_scale <= 0.):
        raise ValueError("Expected a finite regional error bank and positively weighted scenarios")
    region_order = np.argsort(errors, axis=0, kind="stable")
    order_values = np.arange(len(errors))[:, None]
    fractional_rank = np.empty_like(errors)
    np.put_along_axis(fractional_rank, region_order, order_values / max(1, len(errors)-1), axis=0)
    scenario_losses = fractional_rank @ (profiles / profiles.sum(axis=1, keepdims=True)).T
    order = np.argsort(scenario_losses, axis=0, kind="stable")
    inverse = np.empty(order.shape, dtype=np.float64)
    np.put_along_axis(inverse, order, order_values, axis=0)
    affinity = 1. / np.square(1. + inverse/rank_scale)
    # Once the best member in every scenario is covered, a marginal utility
    # tie should favor an observationally plausible member, in any scenario.
    preference = np.lexsort((inverse[:, 0], inverse.min(axis=1)))
    default = int(np.flatnonzero(preference == order[0, 0])[0])
    selected, utility = weighted_facility_cover(affinity[preference], mass, budget, initial=(default,))
    return preference[selected], order, utility

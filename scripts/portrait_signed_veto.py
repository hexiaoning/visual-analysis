"""Diagnostic duplicate veto for two views symmetric about the observation."""
import numpy as np
from portrait_scale_residual import describe, distinct_detail


def signed_detail(a, b, observation):
    # Residuals around the observation can be negatives by construction.
    # In that case fit the blur/sharpening relation to the views themselves.
    def delta(x):
        return x.astype(np.int16)-observation
    if np.array_equal(delta(a), -delta(b)):
        baseline = np.zeros_like(observation)
    else:
        baseline = observation
    return bool(distinct_detail(describe(a, baseline), describe(b, baseline)))

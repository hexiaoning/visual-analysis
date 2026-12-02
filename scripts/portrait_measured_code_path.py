"""Interpolate measured decoder responses between ordered discrete code fields."""

import numpy as np


def interpolate_code_responses(codes, anchors, responses):
    """Estimate features along a code path using adjacent measured states.

    Codes are ordered along the path. Anchors include its endpoints and are
    strictly increasing. Each estimate blends the nearest earlier and later
    measurements in proportion to the Hamming distances to their fields.
    """
    states = np.asarray(codes)
    slots = np.asarray(anchors)
    values = np.asarray(responses, dtype=np.float64)
    if (states.ndim != 2 or not states.size or states.dtype.kind not in "iu"
            or slots.ndim != 1 or not len(slots) or slots.dtype.kind not in "iu"
            or slots[0] != 0 or slots[-1] != len(states)-1 or np.any(slots[:-1] >= slots[1:])
            or values.ndim != 2 or values.shape[0] != len(slots) or not values.shape[1]
            or not np.isfinite(values).all()):
        raise ValueError("Expected ordered code states and finite measurements including both endpoints")
    indexes = np.arange(len(states))
    following = np.searchsorted(slots, indexes)
    earlier = np.maximum(following-1, 0)
    left = np.count_nonzero(states != states[slots[earlier]], axis=1)
    right = np.count_nonzero(states != states[slots[following]], axis=1)
    share = left / np.maximum(left+right, 1)
    result = values[earlier] + share[:, None]*(values[following]-values[earlier])
    result[slots] = values
    return result

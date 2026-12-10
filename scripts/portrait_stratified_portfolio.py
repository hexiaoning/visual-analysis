"""Order physically distinct source hypotheses before opening any references."""

from collections.abc import Hashable, Sequence
from itertools import zip_longest
from math import prod

import numpy as np


def diversity_order(features: np.ndarray) -> tuple[int, ...]:
    """Start near the feature mean, then retain the widest remaining variation."""
    points = np.asarray(features, dtype=np.float64)
    if points.ndim != 2 or min(points.shape) == 0 or not np.isfinite(points).all():
        raise ValueError("Expected a nonempty finite feature matrix")
    centered = points - points.mean(axis=0)
    nearest = np.einsum("ij,ij->i", centered, centered)
    index = int(nearest.argmin())
    nearest.fill(np.inf)
    order = []
    for _ in range(len(points)):
        order.append(index)
        delta = points - points[index]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        nearest[index] = -1
        index = int(nearest.argmax())
    return tuple(order)


def stratified_order(features: np.ndarray, groups: Sequence[Hashable]) -> tuple[int, ...]:
    """Visit each surviving image-formation hypothesis once per round."""
    if len(features) != len(groups) or not len(groups):
        raise ValueError("Expected a group for every candidate")
    members = {}
    for i, group in enumerate(groups):
        members.setdefault(group, []).append(i)
    order_by_group = []
    for indices in members.values():
        order_by_group.append([indices[i] for i in diversity_order(features[indices])])
    return tuple(i for row in zip_longest(*order_by_group) for i in row if i is not None)


def directional_addresses(radices: Sequence[int], feature_options: Sequence[np.ndarray]) -> np.ndarray:
    """Find exact mixed-radix extrema of additive linear image features.

    Each row is a feature and each column is a mutually exclusive choice for
    one digit. The first address for a tied extremum is returned.
    """
    if not len(radices) or len(radices) != len(feature_options):
        raise ValueError("Expected one set of choices per digit")
    if prod(map(int, radices)) - 1 > np.iinfo(np.int64).max:
        raise ValueError("The largest mixed-radix address exceeds int64")
    addresses = np.zeros((2, len(feature_options[0])), dtype=np.int64)
    for radix, options in zip(radices, feature_options, strict=True):
        if radix < 1 or options.shape != (addresses.shape[1], radix):
            raise ValueError("Feature choices must have a consistent shape")
        addresses *= radix
        addresses[0] += options.argmin(axis=1)
        addresses[1] += options.argmax(axis=1)
    return addresses

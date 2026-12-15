"""Allocate local portrait edit ranges under a shared integer camera budget."""

from numbers import Integral

import numpy as np


def _integer_vector(values):
    values = np.asarray(values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in 'iu'
            or int(values.min()) < 0 or int(values.max()) > np.iinfo(np.int64).max):
        raise ValueError("Expected a nonnegative integer vector fitting int64")
    return values.astype(np.int64, copy=False)


def _energy(values):
    # A single squared sensor numerator can overflow int64.
    return sum(int(x)**2 for x in values)


class LocalSensorBudget:
    """Expand one region at a time without invalidating existing candidates.

    The initial envelope bounds the absolute baseline residual on every
    sensor channel. Each local menu contributes its maximum absolute change
    per channel. Distinct regions add their envelopes even where supports
    overlap. Alternatives within the same region are mutually exclusive,
    so expanding a menu only adds increases of that region's maximum.
    """

    def __init__(self, baseline, peak, energy):
        self._total = _integer_vector(baseline).copy()
        if (not isinstance(peak, Integral) or not 0 <= int(peak) <= np.iinfo(np.int64).max
                or not isinstance(energy, Integral) or int(energy) < 0):
            raise ValueError("Invalid integer limits")
        self.peak = int(peak)
        self.limit = int(energy)
        self._energy = _energy(self._total)
        if self._energy > self.limit or self._total.max() > self.peak:
            raise ValueError("Baseline exceeds the camera budget")
        self._regions = {}

    @property
    def energy(self):
        return self._energy

    @property
    def envelope(self):
        return self._total.copy()

    def register(self, region, indices):
        """Declare the fixed sensor support of a region before adding options."""
        indices = _integer_vector(indices)
        if (region in self._regions or indices.max() >= self._total.size
                or np.any(indices[1:] <= indices[:-1])):
            raise ValueError("Use a new region and sorted unique sensor indices")
        self._regions[region] = (indices.copy(), np.zeros_like(indices))

    def admit(self, region, absolute_change):
        """Add an option if every cross-region combination remains feasible."""
        indices, prior = self._regions[region]
        change = _integer_vector(absolute_change)
        if change.shape != prior.shape:
            raise ValueError("Change does not match the registered support")
        grows = change > prior
        if not grows.any():
            return True
        selection = indices[grows]
        old = self._total[selection]
        extra = change[grows] - prior[grows]
        if np.any(extra > self.peak - old):
            return False
        new = old + extra
        updated = self._energy + _energy(new) - _energy(old)
        if updated > self.limit:
            return False
        self._total[selection] = new
        prior[grows] = change[grows]
        self._energy = updated
        return True

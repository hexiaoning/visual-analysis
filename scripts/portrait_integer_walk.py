"""Advance a discrete source image through exact, observable ray intervals."""

from dataclasses import dataclass

import numpy as np

from portrait_integer_ray import certified_interval


@dataclass(frozen=True)
class SourceState:
    pixels: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class SourceRay:
    state: SourceState
    direction: np.ndarray
    lower_slope: np.ndarray
    upper_slope: np.ndarray
    first: int
    last: int

    def at(self, step: int) -> SourceState:
        if not isinstance(step, (int, np.integer)) or not self.first <= step <= self.last:
            raise ValueError("The step is outside the certified interval")
        return SourceState(self.state.pixels + step * self.direction,
                           self.state.lower + step * self.lower_slope,
                           self.state.upper + step * self.upper_slope)


def bound_ray(state, direction, lower_slope, upper_slope, peak, energy):
    first, last = certified_interval(state.pixels, direction, state.lower, state.upper,
                                     lower_slope, upper_slope, peak, energy)
    return SourceRay(state, direction, lower_slope, upper_slope, first, last)

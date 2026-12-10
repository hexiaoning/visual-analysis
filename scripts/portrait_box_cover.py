"""Grow one reference-centered cover using envelopes of known RGB8 families."""

from dataclasses import dataclass
from math import prod
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class BoxCover:
    members: tuple
    lower: np.ndarray
    upper: np.ndarray


def grow_box_cover(seed, order, boxes, accepts, *, limit):
    """Only extend a cover when the entire enlarged interval passes its check.

    The callback must always check the same representative. It can be a cheap
    screening predicate if a full check of the resulting interval follows.
    """
    if not isinstance(limit, int) or limit < 1 or seed not in boxes:
        raise ValueError("Expected an existing seed and positive member limit")
    lo, hi = boxes[seed]
    if (not lo.size or lo.dtype != np.uint8 or hi.dtype != np.uint8 or lo.shape != hi.shape
            or np.any(lo > hi)):
        raise ValueError("Expected bounded RGB8 intervals of matching shape")
    if not accepts(lo, hi):
        return None
    members = [seed]
    for route in order:
        if len(members) == limit:
            break
        if route in members:
            continue
        lower, upper = boxes[route]
        if (lower.dtype != np.uint8 or upper.dtype != np.uint8 or lo.shape != lower.shape
                or hi.shape != upper.shape or np.any(lower > upper)):
            raise ValueError("A proposed interval does not match the seed")
        trial_lo, trial_hi = np.minimum(lo, lower), np.maximum(hi, upper)
        if accepts(trial_lo, trial_hi):
            lo, hi = trial_lo, trial_hi
            members.append(route)
    return BoxCover(tuple(members), lo, hi)


class RGB8SourceBox:
    """Count and address every integer RGB8 image in a certified source interval."""

    def __init__(self, lower, upper):
        if (not lower.size or lower.dtype != np.uint8 or upper.dtype != np.uint8
                or lower.shape != upper.shape or np.any(lower > upper)):
            raise ValueError("Expected compatible, ordered RGB8 limits")
        self.lower, self.upper = lower.copy(), upper.copy()
        self.lower.setflags(write=False)
        self.upper.setflags(write=False)
        self.radices = (np.int16(upper) - np.int16(lower) + 1).ravel()
        self.radices.setflags(write=False)
        counts = np.bincount(self.radices)
        self.count = prod(radix**int(number) for radix, number in enumerate(counts) if number)

    def decode(self, address):
        """Decode in C-order, using the final varying channel as the low digit."""
        if not isinstance(address, Integral) or not 0 <= address < self.count:
            raise ValueError("Address is outside the RGB8 source box")
        remaining = int(address)
        pixels = self.lower.ravel().copy()
        for i in np.flatnonzero(self.radices > 1)[::-1]:
            remaining, digit = divmod(remaining, int(self.radices[i]))
            pixels[i] += digit
        return pixels.reshape(self.lower.shape)

    def separating_channel(self, other):
        """Return an exact interval witness for non-overlapping RGB8 source boxes."""
        if self.lower.shape != other.lower.shape:
            raise ValueError("Expected source boxes in the same RGB8 layout")
        separate = np.flatnonzero((self.lower > other.upper) | (other.lower > self.upper))
        return int(separate[0]) if len(separate) else None

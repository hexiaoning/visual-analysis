"""Compact exact addresses for independent edits to disjoint RGB8 tiles."""

from math import prod
from numbers import Integral

import numpy as np


class TileCodes:
    """A duplicate-free Cartesian product of local menus on one anchor.

    Upstream code must certify the combined optical error budget. This class
    checks disjointness, integer ranges and injectivity, without inferring any
    probabilistic or perceptual meaning from the number of addresses.
    """

    def __init__(self, base, boxes, options):
        if base.ndim != 3 or base.shape[2] != 3 or base.dtype != np.uint8 or not base.size:
            raise ValueError("An RGB8 anchor is required")
        self._base = base.copy()
        self._patches = []
        used = np.zeros(base.shape[:2], dtype=bool)
        for (t, l, b, r), menu in zip(boxes, options, strict=True):
            if (not all(isinstance(i, Integral) for i in (t, l, b, r))
                    or not 0 <= t < b <= used.shape[0] or not 0 <= l < r <= used.shape[1]
                    or used[t:b, l:r].any()):
                raise ValueError("Tiles must be disjoint and fit the image")
            used[t:b, l:r] = True
            menu = np.asarray(menu)
            if (menu.ndim != 4 or menu.dtype.kind != 'i' or not len(menu)
                    or menu.shape[1:] != (b-t, r-l, 3) or np.any(menu[0])
                    or menu.min() < -255 or menu.max() > 255):
                raise ValueError("Each signed menu must start with the unchanged tile")
            values = base[t:b, l:r] + menu.astype(np.int16)
            if values.min() < 0 or values.max() > 255:
                raise ValueError("A tile would clip outside RGB8")
            unique = {}
            for i, patch in enumerate(values.astype(np.uint8)):
                unique.setdefault(patch.tobytes(), i)
            if len(unique) > 1:
                pixels = values[list(unique.values())].astype(np.uint8)
                self._patches.append((np.s_[t:b, l:r], pixels))
        self.count = prod(len(pixels) for _, pixels in self._patches)

    def decode(self, address):
        if not isinstance(address, Integral) or not 0 <= address < self.count:
            raise IndexError("Tile address outside the product")
        address = int(address)
        photo = self._base.copy()
        for box, pixels in reversed(self._patches):
            address, digit = divmod(address, len(pixels))
            photo[box] = pixels[digit]
        return photo

    def nearest_address(self, target):
        """Diagnostic projection of a supplied target for post-freeze evaluation."""
        if target.shape != self._base.shape or target.dtype != np.uint8:
            raise ValueError("Target and anchor must use identical RGB8 layouts")
        address = 0
        for box, pixels in self._patches:
            delta = pixels.astype(np.int32) - target[box]
            cost = (delta * delta).sum(axis=(1, 2, 3), dtype=np.int64)
            address = address * len(pixels) + int(cost.argmin())
        return address

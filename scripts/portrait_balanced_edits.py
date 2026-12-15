"""Reproducible balanced sweeps over blur-conditioned local edit menus."""

from hashlib import sha256
from numbers import Integral

import numpy as np


def balanced_edits(image_digest, widths, block):
    """Return one independently decodable block of nonzero local choices.

    Widths include the baseline. Each column covers every available change
    once per complete cycle. A region with only its baseline stays fixed.
    Blocks depend on the input digest and block number, never on a target.
    """
    if not isinstance(image_digest, bytes) or len(image_digest) != 32:
        raise ValueError("Expected a SHA-256 digest of the blurry image")
    widths = tuple(widths)
    if (not widths or not isinstance(block, Integral) or not 0 <= block < 2**64
            or any(not isinstance(n, Integral) or not 1 <= n <= 256 for n in widths)):
        raise ValueError("Invalid block number or per-region menu size")
    length = max(1, max(map(int, widths)) - 1)
    labels = np.zeros((length, len(widths)), dtype=np.uint8)
    prefix = b"portrait-balanced-v1" + image_digest + int(block).to_bytes(8, 'big')
    for index, width in enumerate(widths):
        if width == 1:
            continue
        key = prefix + index.to_bytes(8, 'big')
        options = range(1, int(width))
        order = sorted(options, key=lambda n: sha256(key + bytes([n])).digest())
        labels[:, index] = np.resize(np.asarray(order, dtype=np.uint8), length)
    return labels


class BalancedGallery:
    """Decode ranked RGB8 candidates without rendering preceding addresses.

    Each parent has an RGB8 base and a menu index. The menus comprise signed
    pixel changes at nonoverlapping boxes; option zero must be unchanged.
    This decoder relies on upstream certification of the camera constraints.
    """

    def __init__(self, image_digest, parents, assignments, boxes, menus, blocks):
        from itertools import accumulate
        from bisect import bisect_right

        self._lookup = bisect_right
        self.seed = image_digest
        self.parents = np.asarray(parents)
        self.assignments = tuple(assignments)
        self.boxes = tuple(tuple(box) for box in boxes)
        self.menus = tuple(tuple(np.asarray(g) for g in m) for m in menus)
        if (self.parents.ndim != 4 or self.parents.shape[3] != 3 or self.parents.dtype != np.uint8
                or not self.parents.size or not self.boxes or not self.menus
                or len(self.assignments) != len(self.parents)
                or not isinstance(blocks, Integral) or not 1 <= blocks <= 2**64
                or any(not isinstance(j, Integral) or not 0 <= j < len(self.menus)
                       for j in self.assignments)):
            raise ValueError("Invalid gallery, block count or parent assignments")
        _, h, w, _ = self.parents.shape
        taken = np.zeros((h, w), dtype=bool)
        for t, l, b, r in self.boxes:
            if (not all(isinstance(v, Integral) for v in (t, l, b, r))
                    or not 0 <= t < b <= h or not 0 <= l < r <= w or taken[t:b, l:r].any()):
                raise ValueError("Gallery boxes must be disjoint and within the parent")
            taken[t:b, l:r] = True
        self.widths = []
        for m in self.menus:
            for (t, l, b, r), g in zip(self.boxes, m, strict=True):
                if (g.dtype.kind != 'i' or g.ndim != 4 or g.shape[1:] != (b-t, r-l, 3)
                        or not 1 <= len(g) <= 256 or np.any(g[0]) or g.min() < -255 or g.max() > 255):
                    raise ValueError("Invalid signed changes for a gallery region")
            widths = tuple(map(len, m))
            balanced_edits(self.seed, widths, 0)
            self.widths.append(widths)
        lengths = [max(1, max(w) - 1) for w in self.widths]
        self._stops = tuple(accumulate(lengths[j] * int(blocks) for j in self.assignments))

    @property
    def address_count(self):
        return self._stops[-1]

    def decode(self, address):
        if not isinstance(address, Integral) or not 0 <= address < self.address_count:
            raise IndexError("Candidate address outside gallery")
        parent = self._lookup(self._stops, int(address))
        local = int(address) - (self._stops[parent - 1] if parent else 0)
        j = self.assignments[parent]
        widths = self.widths[j]
        block, row = divmod(local, max(1, max(widths) - 1))
        codes = balanced_edits(self.seed, widths, block)[row]
        result = self.parents[parent].copy()
        for (t, l, b, r), changes, code in zip(self.boxes, self.menus[j], codes, strict=True):
            patch = result[t:b, l:r].astype(np.int16) + changes[code].astype(np.int16)
            if patch.min() < 0 or patch.max() > 255:
                raise ArithmeticError("Candidate exceeds the RGB8 range")
            result[t:b, l:r] = patch
        return result

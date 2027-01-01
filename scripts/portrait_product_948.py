"""Random-access family of portrait hypotheses for one quantized observation.

Indices and local translations address hypotheses, never an extra input photo.
The dictionary must be fixed independently of the test references.
"""
import cv2
import numpy as np

from portrait_shared_observation_942 import project


class Family:
    def __init__(self, code, levels, bank):
        if (bank.ndim != 3 or bank.shape[1:] != (512, 512) or not len(bank)
                or bank.dtype != np.uint8):
            raise ValueError("Expected a nonempty 512px monochrome dictionary")
        self.code = code.copy()
        self.levels = levels
        self.bank = bank
        # Validate the camera even when the first requested hypothesis is a base.
        project(self.code, levels, bank[0])
        y, x = np.mgrid[:512, :512].astype('f')
        masks = []
        for u, v, w, h in [(192, 224, 67, 60), (320, 224, 67, 60),
                           (256, 305, 61, 40), (256, 380, 87, 52)]:
            d = ((x-u)/w)**4+((y-v)/h)**4
            masks.append(np.clip(2.-d, 0., 1.))
        m = np.stack(masks)
        self.weights = m/np.maximum(m.sum(0), 1.)

    @property
    def size(self):
        """Number of addresses, including coincident images."""
        return len(self.bank)*(len(self.bank)*21**2)**4

    def decode(self, address):
        if type(address) is not int or not 0 <= address < self.size:
            raise ValueError("Address out of range")
        address, base = divmod(address, len(self.bank))
        parts = []
        for _ in range(4):
            address, k = divmod(address, len(self.bank))
            address, dx = divmod(address, 21)
            address, dy = divmod(address, 21)
            parts.append((k, dx-10, dy-10))
        return base, parts

    def encode(self, base, parts):
        n = len(self.bank)
        if len(parts) != 4 or type(base) is not int or not 0 <= base < n:
            raise ValueError("Invalid base or number of regions")
        a = 0
        for k, dx, dy in reversed(parts):
            if (any(type(v) is not int for v in (k, dx, dy)) or
                    not 0 <= k < n or max(abs(dx), abs(dy)) > 10):
                raise ValueError("Invalid local hypothesis")
            a = ((a*21+dy+10)*21+dx+10)*n+k
        return a*n+base

    def render(self, address):
        base, parts = self.decode(address)
        x = self.bank[base].astype('f')
        result = x.copy()
        for mask, (k, dx, dy) in zip(self.weights, parts):
            if k == base and dx == dy == 0:
                continue
            # The support lies over 10 pixels from the border, so no wrap is visible.
            donor = np.roll(self.bank[k], (-dy, -dx), (0, 1)).astype('f')
            delta = donor-x
            result += mask*(delta-cv2.GaussianBlur(delta, (0, 0), 15.))
        return project(self.code, self.levels, np.rint(result).clip(0, 255).astype(np.uint8))

    def preview(self, count):
        """Yield bases and deterministic independent combinations without references."""
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive preview count")
        rng = np.random.default_rng(948)
        for i in range(count):
            base = i % len(self.bank)
            if i % 2 == 0:
                parts = [(base, 0, 0)]*4
            else:
                parts = [(int(rng.integers(len(self.bank))), int(rng.integers(-10, 11)),
                          int(rng.integers(-10, 11))) for _ in range(4)]
            a = self.encode(base, parts)
            yield a, self.render(a)

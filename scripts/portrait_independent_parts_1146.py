"""Independent exact-replay portrait tiles and a separable fine-detail audit."""
from itertools import product
from math import prod

import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for
from portrait_pose_control_1012 import WINDOWS

# Non-overlapping, whole sensor cells with room for the 4px fine-band halo.
BOXES = ((128, 192, 240, 272), (272, 192, 384, 272),
         (208, 288, 304, 320), (176, 336, 336, 416))


SUBREGIONS = ((128, 192, 176, 272), (192, 192, 240, 272),
              (272, 192, 320, 272), (336, 192, 384, 272),
              (208, 288, 256, 320), (272, 288, 304, 320),
              (176, 336, 224, 416), (240, 336, 272, 416), (288, 336, 336, 416))


def tiles(bank, box, shifts, obs=None, taper=12.):
    x, y, r, b = box
    base = bank[0, y:b, x:r]
    v, u = np.indices(base.shape[:2], dtype='f')
    border = np.minimum.reduce([u, v, r-x-1-u, b-y-1-v])
    weight = np.sin(np.minimum(border/taper, 1.)*np.pi/2)**2
    if obs is not None:
        cam = camera_for(obs)
        s = cam.scale
        target = obs[y//s:b//s, x//s:r//s]
    for pic in bank:
        for dy, dx in product(shifts, repeat=2):
            other = pic[y+dy:b+dy, x+dx:r+dx]
            tile = np.uint8(np.rint(base+weight[..., None]*(other.astype('f')-base)))
            if obs is not None:
                tile = cam.project_smooth(target, tile)
                if not cam.contains(target, tile):
                    raise ArithmeticError("tile replay failed")
            yield tile


class PortraitFamily:
    """An addressable product of generated patches, not a claim of distinct identities."""
    def __init__(self, bank, obs=None, shifts=(0, -2, 2, -4, 4), subdivide=False):
        if (bank.ndim != 4 or not len(bank) or bank.shape[1:] != (512, 512, 3)
                or bank.dtype != np.uint8 or not shifts or shifts[0] != 0
                or len(set(shifts)) != len(shifts)
                or any(type(x) is not int or abs(x) > 12 for x in shifts)):
            raise ValueError('invalid bank or shifts')
        self.base = bank[0].copy()
        if obs is not None:
            self.base = camera_for(obs).project_smooth(obs, self.base)
            bank = bank.copy()
            bank[0] = self.base
        self.boxes = SUBREGIONS if subdivide else BOXES
        self.parts = [np.stack(list(tiles(bank, box, shifts, obs, 7. if subdivide else 12.)))
                      for box in self.boxes]
        self.size = prod(map(len, self.parts))

    @classmethod
    def from_observation(cls, obs, encode, decode, **options):
        """Build the family from one observation and an offline split GFPGAN."""
        from portrait_context_contrast_1145 import hypotheses
        bank = np.stack([pic for pic, _ in hypotheses(obs, encode, decode)])
        return cls(bank, obs, **options)

    def decode(self, address):
        if len(address) != len(self.boxes):
            raise ValueError("expected one index per region")
        out = self.base.copy()
        for j, options, (x, y, r, b) in zip(address, self.parts, self.boxes):
            if type(j) is not int or not 0 <= j < len(options):
                raise ValueError('invalid tile index')
            out[y:b, x:r] = options[j]
        return out


def high(pic):
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    return gray - cv2.GaussianBlur(gray, (9, 9), 1.)


def coefficients(family, references):
    """Evaluation only. Decompose numerator and denominator over disjoint filter supports."""
    mask = np.zeros((512, 512), bool)
    for x, y, w in WINDOWS:
        mask[y:y+88, x:x+w] = True
    refs = np.stack([high(pic) for pic in references]).astype('d')
    base = high(family.base).astype('d')
    energy = (refs[:, mask]**2).sum(1)+1.e-6
    terms = []
    for options, (x, y, r, b) in zip(family.parts, family.boxes):
        roi = np.s_[y-4:b+4, x-4:r+4]
        crop = family.base[y-8:b+8, x-8:r+8].copy()
        keep = mask[roi].copy()
        mask[roi] = False
        target = refs[:, roi[0], roi[1]][:, keep]
        values = []
        for tile in options:
            crop[8:-8, 8:-8] = tile
            signal = high(crop)[4:-4, 4:-4][keep].astype('d')
            values.append(np.stack([2*(target*signal).sum(1),
                                    np.full(len(refs), signal@signal)], axis=1))
        terms.append(np.stack(values))
    constant = np.stack([2*(refs[:, mask]*base[mask]).sum(1),
                         energy+base[mask]@base[mask]], axis=1)
    return constant, terms


def maximum(constant, terms):
    """Binary search the maximum ratio; for fixed score, each tile is independent."""
    if not np.isfinite(constant).all() or constant[1] <= 0 or not terms or any(
            t.ndim != 2 or t.shape[1] != 2 or not len(t) or not np.isfinite(t).all()
            or np.any(t[:, 1] < 0) for t in terms):
        raise ValueError('invalid coefficients')
    lo, hi = -1., 1.
    for _ in range(44):
        mid = (lo+hi)/2
        gains = [t[:, 0]-mid*t[:, 1] for t in terms]
        if constant[0]-mid*constant[1]+sum(g.max() for g in gains) >= 0:
            lo = mid
        else:
            hi = mid
    address = [int(np.argmax(t[:, 0]-lo*t[:, 1])) for t in terms]
    return address, hi
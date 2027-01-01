"""Calibrate a low-replay-cost switch between a portrait and four refinements."""
from dataclasses import dataclass

import numpy as np


def _costs(values):
    x = np.asarray(values, dtype=float)
    if x.shape[-1:] != (4,) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected four nonnegative replay errors per sample")
    return x.mean(axis=-1)


@dataclass(frozen=True)
class MotionRule:
    # Slot 0 is the anchor; slots 1-4 are fixed learned-motion refinements.
    slot: int
    limit: float

    def __post_init__(self):
        if (type(self.slot) is not int or not 0 <= self.slot <= 4
                or not np.isfinite(self.limit) or self.limit < 0):
            raise ValueError("Invalid motion rule")

    def choose(self, costs, fit):
        value = _costs(costs)
        f = np.asarray(fit, dtype=float)
        if (value.ndim or f.shape != (5,) or not np.isfinite(f).all()
                or (f < 0).any() or (f > 1).any()):
            raise ValueError("Expected one input and five similarities")
        if value <= self.limit and f[self.slot] >= .75:
            return self.slot
        return 0 if f[0] >= .75 else None


def calibrate(costs, hits, fit):
    """Maximize hits on calibration groups, breaking ties by fewer switches.

    Never split identical costs across a decision boundary. The anchor wins
    if no feasible threshold yields a strictly positive gain.
    """
    x = _costs(costs)
    y, f = np.asarray(hits), np.asarray(fit, dtype=float)
    if (x.ndim != 1 or not x.size or y.shape != (len(x), 5, 4)
            or y.dtype != bool or f.shape != y.shape[:2]
            or not np.isfinite(f).all() or (f < 0).any() or (f > 1).any()):
        raise ValueError("Expected per-candidate matches for four exposures")
    count = y.sum(axis=2)
    base = count[:, 0]*(f[:, 0] >= .75)
    best = (0, 0, 0)
    rule = MotionRule(0, 0.)
    for limit in np.unique(x):
        for j in range(1, 5):
            use = (x <= limit) & (f[:, j] >= .75)
            rank = (int((count[use, j]-base[use]).sum()), -int(use.sum()), -j)
            if rank > best:
                rule, best = MotionRule(j, float(limit)), rank
    return rule


def preserve_detail(anchor, refined):
    """Transfer the coarse correction without replacing the anchor's fine edges."""
    import cv2
    for picture in (anchor, refined):
        if picture.shape != (512, 512, 3) or picture.dtype != np.uint8:
            raise ValueError("Expected aligned BGR8 portraits")
    correction = refined.astype(np.float32)-anchor.astype(np.float32)
    coarse = cv2.GaussianBlur(correction, (0, 0), 3.)
    return np.rint(anchor+coarse).clip(0, 255).astype(np.uint8)

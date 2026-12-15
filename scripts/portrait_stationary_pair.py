"""Blind stationary-blur hypotheses around a common sparse-gradient solution.

Offline research module. The caller supplies the single-photo optical estimates,
the learned inverse and the local facial distance function.
"""
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    pixels: np.ndarray
    scale: float
    rms: float
    peak: float
    detail: float

    @property
    def digest(self):
        return sha256(self.pixels.tobytes()).hexdigest()


@dataclass(frozen=True)
class Selection:
    camera: int
    center: Candidate
    retained: tuple[Candidate, ...]
    gaps: dict


def detail(image):
    """Mean absolute high-pass amplitude on the middle three quarters, in RGB8 units."""
    y = np.mean(image, axis=2, dtype=np.float32)
    residual = y-cv2.GaussianBlur(y, (0, 0), 1.)
    h, w = y.shape
    return float(np.mean(np.abs(residual[h//8:h-h//8, w//8:w-w//8])))


def probe(raw, base, step, scale, replay):
    """Certify the clipped, quantized pixels that will actually be returned."""
    if base.shape != raw.shape or step.shape != raw.shape:
        raise ValueError("Unaligned hypothesis")
    pixels = base+scale*step
    if not np.isfinite(pixels).all():
        raise ValueError("Nonfinite optical inverse")
    image = np.uint8(np.rint(255.*np.clip(pixels, 0., 1.)))
    if np.array_equal(image, raw):
        return None
    rms, peak = replay(image)
    if not (0. <= rms <= .0055 and 0. <= peak <= .018):
        return None
    return Candidate(image, scale, float(rms), float(peak), detail(image))


def choose(raw, predictions, compare, gate):
    """Each prediction is (learned base, sparse correction, bound replay function).

    The camera with lowest measured error at unit correction anchors both
    endpoints. Candidate separation is measured before any reference scoring.
    """
    if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3
            or min(raw.shape[:2]) < 8 or not np.isfinite(gate) or gate <= 0.):
        raise ValueError("Expected RGB8 image and positive appearance threshold")
    winner = None
    for index, (base, step, replay) in enumerate(predictions):
        center = probe(raw, base, step, 1., replay)
        if center is not None and (winner is None or center.rms < winner[1].rms):
            winner = index, center, base.copy(), step.copy(), replay
    if winner is None:
        return None
    index, center, base, step, replay = winner
    endpoints = tuple(probe(raw, base, step, s, replay) for s in (2.25, -.25))
    # A constant uint8 patch can leave ~1.5e-5 after a float32 Gaussian blur.
    floor = max(detail(raw), 1.e-4)
    fallback = Selection(index, center, (center,), {})
    if any(c is None or c.detail <= floor for c in endpoints):
        return fallback
    left, right = (c.pixels for c in endpoints)
    if np.array_equal(left, right):
        return fallback
    forward, backward = compare(left, right), compare(right, left)
    gaps = {}
    for side in (128, 256, 512):
        for part in ('eye-left', 'eye-right', 'nose', 'mouth'):
            key = f'{side}:{part}'
            a, b = forward.get(key), backward.get(key)
            if a is None or b is None or not np.isfinite([a, b]).all() or min(a, b) < 0.:
                return fallback
            gaps[key] = float(min(a, b))
    kept = endpoints if max(gaps.values()) > gate else (center,)
    return Selection(index, center, kept, gaps)

"""Local mouth proposals and a quantization-aware replay correction bound."""

import cv2
import numpy as np

from portrait_lower_face import lower_face_support


def mouth_resampler(image, landmarks):
    """Build a mouth warp whose optional bend moves the center relative to the corners."""
    picture = np.asarray(image)
    if picture.ndim != 3 or picture.shape[-1] != 3 or picture.dtype != np.uint8 or not picture.size:
        raise ValueError("Expected a nonempty BGR8 portrait")
    marks = np.asarray(landmarks, dtype=np.float64)
    support = lower_face_support(marks, picture.shape[:2])
    left, right = marks[76], marks[82]
    axis = right - left
    width = np.linalg.norm(axis)
    if width < 1.:
        raise ValueError("Mouth corners must define a frame")
    forward = (axis / width).astype(np.float32)
    down = np.array([-forward[1], forward[0]], dtype=np.float32)
    center = (left + right) * .5
    y, x = np.indices(picture.shape[:2], dtype=np.float32)
    u = (x - center[0]) * forward[0] + (y - center[1]) * forward[1]
    v = (x - center[0]) * down[0] + (y - center[1]) * down[1]
    radius = np.hypot(u / (1.33 * width), v / (.78 * width))
    t = np.clip((1. - radius) / .42, 0., 1.)
    support *= (t * t * (3. - 2. * t)).astype(np.float32)

    bend_weight = np.clip(1. - (2. * u / width)**2, 0., 1.)

    def resample(dx, dy, width_ratio, aperture_ratio, *, bend=0.):
        hypothesis = np.array([dx, dy, width_ratio, aperture_ratio, bend], dtype=np.float64)
        if not np.isfinite(hypothesis).all() or np.any(hypothesis[2:4] <= 0.):
            raise ValueError("Expected finite offsets and positive mouth scales")
        du = support * ((u - dx) / width_ratio - u)
        dv = support * ((v - dy - bend*bend_weight) / aperture_ratio - v)
        mx = (x + du * forward[0] + dv * down[0]).astype(np.float32)
        my = (y + du * forward[1] + dv * down[1]).astype(np.float32)
        return cv2.remap(picture, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return resample, support == 0.


def replay_correction_bound(camera, observation, preserve):
    """Return the least possible squared integer edit cost ignoring pixel clipping."""
    obs = np.asarray(observation)
    fixed = np.asarray(preserve)
    shape = tuple(s * camera.scale for s in obs.shape[:2])
    if fixed.dtype != np.bool_ or fixed.shape != shape:
        raise ValueError("Expected a boolean preserve mask at the proposal size")
    lo, hi = camera.bounds(obs)
    free = np.repeat((~fixed).reshape(obs.shape[0], camera.scale, obs.shape[1],
                                     camera.scale).sum(axis=(1, 3))[..., None], 3, axis=2)
    divisor = np.maximum(free, 1)

    def cost(proposal):
        sums = camera.blocks(proposal).sum(axis=1, dtype=np.int64).reshape(obs.shape)
        gaps = np.abs(sums - np.clip(sums, lo, hi))
        if np.any(lo > hi) or np.any((free == 0) & (gaps != 0)):
            return float("inf")
        parts, residual = np.divmod(gaps, divisor)
        square = (free - residual) * parts**2 + residual * (parts + 1)**2
        return int(square.sum())

    return cost

"""Carry sub-block structure from one portrait proposal into another model."""

import cv2
import numpy as np


CASCADE_SCALES = (0.15, 0.28, 0.45)


def cascade_guide(proposal, proxy, block, scale):
    """Add softened detail from a clear proposal to the original guidance image."""
    clear, observed = np.asarray(proposal), np.asarray(proxy)
    if (clear.shape != observed.shape or clear.ndim != 3 or clear.shape[-1] != 3
            or not clear.size or clear.dtype != np.uint8 or observed.dtype != np.uint8
            or not isinstance(block, int) or block < 2 or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Expected matching BGR images and a positive block scale")
    height, width = clear.shape[:2]
    if height % block or width % block:
        raise ValueError("Image dimensions must be divisible by the observation block")
    low = cv2.GaussianBlur(clear.astype(np.float32), (0, 0), block * scale)
    coarse = low.reshape(height // block, block, width // block, block, 3).mean(axis=(1, 3))
    detail = low - cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.rint(np.clip(observed + detail, 0, 255)).astype(np.uint8)


def cascade_regions(points, shape):
    """Locate soft eyewear and lower-face supports in the eye-axis frame."""
    marks = np.asarray(points, dtype=np.float64)
    if (marks.shape != (98, 2) or not np.isfinite(marks).all()
            or len(shape) != 2 or min(shape) < 1):
        raise ValueError("Expected 98 finite landmarks and a positive image size")
    left, right = marks[60:68].mean(axis=0), marks[68:76].mean(axis=0)
    axis = right - left
    span = np.linalg.norm(axis)
    if span < 1:
        raise ValueError("The two eyes must define a face axis")
    angle = axis / span
    down = np.array([-angle[1], angle[0]])
    center = (left + right) * .5
    y, x = np.ogrid[:shape[0], :shape[1]]
    u = ((x - center[0]) * angle[0] + (y - center[1]) * angle[1]) / span
    v = ((x - center[0]) * down[0] + (y - center[1]) * down[1]) / span
    chin = np.clip((marks[16] - center) @ down / span, 1.05, 1.90)

    def smooth(value):
        t = np.clip(value, 0., 1.)
        return t * t * (3. - 2. * t)

    split = smooth((v - .25) / .28)
    eyes = (1. - split) * smooth((1. - np.hypot(u / 1.16, (v - .01) / .49)) / .34)
    lower = split * smooth((1. - np.hypot(u / 1.12, (v - .65 * chin) / (.62 * chin))) / .35)
    return {
        "eyes": eyes.astype(np.float32),
        "lower": lower.astype(np.float32),
        "both": (1. - (1. - eyes) * (1. - lower)).astype(np.float32),
    }


def mix_regional_replay(camera, observation, base, alternate, support):
    """Mix two compatible portraits while preserving base pixels outside support."""
    first, second = np.asarray(base), np.asarray(alternate)
    weights = np.asarray(support, dtype=np.float32)
    if (first.dtype != np.uint8 or second.dtype != np.uint8 or first.shape != second.shape
            or first.ndim != 3 or first.shape[-1] != 3 or not first.size
            or weights.shape != first.shape[:2] or not np.isfinite(weights).all()
            or weights.min() < 0 or weights.max() > 1):
        raise ValueError("Expected aligned RGB8 portraits and spatial weights in [0, 1]")
    anchor = first.astype(np.float32)
    draft = np.rint(anchor + (second - anchor) * weights[..., None]).astype(np.uint8)
    return camera.project_smooth(observation, draft, preserve=weights == 0)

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

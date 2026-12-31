"""Single-input detail projection under a specified box observation model."""
import cv2
import numpy as np


def block_mean(image, side):
    h, w, c = image.shape
    return image.reshape(h//side, side, w//side, side, c).mean((1, 3), dtype=np.float32)


def project_detail(source, proposal, side, passes=6):
    """Correct low frequencies smoothly, then match block means to within half a level.

    The caller supplies a sharp proposal derived from the input alone. Matching
    box observations makes no claim about the true acquisition process.
    """
    if (source.ndim != 3 or source.shape != proposal.shape or source.shape[-1] != 3
            or not source.size or source.dtype != np.uint8 or proposal.dtype != np.uint8
            or not isinstance(side, int) or side < 1 or any(n % side for n in source.shape[:2])
            or not isinstance(passes, int) or passes < 0):
        raise ValueError("Expected equally sized BGR8 images tiled by the block side")
    h, w = source.shape[:2]
    target = block_mean(source, side)
    y = proposal.astype(np.float32)
    for _ in range(passes):
        correction = cv2.resize(target-block_mean(y, side), (w, h), interpolation=cv2.INTER_CUBIC)
        y = np.clip(y+correction, 0, 255)

    # Shift each block toward its required mean without exceeding channel limits.
    # Remaining capacity bounds the step, including fully saturated patches.
    current = block_mean(y, side)
    up = target > current
    capacity = np.where(up, 255-current, current)
    ratio = np.abs(target-current) / np.maximum(capacity, 1.e-6)
    blocks = y.reshape(h//side, side, w//side, side, 3)
    blocks *= (1-ratio)[:, None, :, None]
    blocks += (255*ratio*up)[:, None, :, None]
    return np.rint(y).clip(0, 255).astype(np.uint8)

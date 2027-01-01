"""Prepare training labels only, never available at single-image inference."""
import cv2
import numpy as np


def midpoint_velocity(forward, reverse):
    """Map bidirectional endpoint motion to a center-to-source sampling field."""
    if (forward.ndim != 3 or forward.shape[-1] != 2 or forward.shape != reverse.shape
            or min(forward.shape[:2]) < 4 or forward.dtype != np.float32
            or reverse.dtype != np.float32 or not np.isfinite(forward).all()
            or not np.isfinite(reverse).all()):
        raise ValueError("Expected two matching finite HWC float32 flow maps")
    h, w = forward.shape[:2]
    y, x = np.indices((h, w), dtype='f')

    def pull(motion):
        u, v = cv2.split(motion*.5)
        return cv2.remap(motion, x-u, y-v, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    left, right = pull(forward), pull(reverse)
    confidence = np.exp(-.125*((left+right)**2).sum(-1))
    move = .25*(right-left)*confidence[..., None]
    reduced = cv2.resize(move, (w//4, h//4), interpolation=cv2.INTER_AREA)
    return reduced.transpose(2, 0, 1)

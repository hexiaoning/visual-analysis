"""Render predicted exposure clips while preserving their discrete weighted mean."""
import numpy as np


def render_clips(observation, offsets):
    """Return eight BGR candidates and enforce exact 1:2:2:1 integration."""
    if (observation.dtype != np.uint8 or observation.ndim != 3 or observation.shape[2] != 3
            or offsets.shape != (8, *observation.shape[:2]) or not np.isfinite(offsets).all()):
        raise ValueError("Expected BGR8 image and two sets of four offsets")
    lo = -observation.min(2).astype('i')
    hi = 255-observation.max(2).astype('i')
    x = offsets.reshape(2, 4, *lo.shape).astype('f')
    # Set the endpoint sum first so the middle pair has an integral target.
    def pair(a, b, total):
        left = np.rint(.5*(a-b+total)).astype('i')
        left = np.clip(left, np.maximum(lo, total-hi), np.minimum(hi, total-lo))
        return left, total-left
    target = np.rint((x[:, 0]+x[:, 3]-2*x[:, 1]-2*x[:, 2])/4.).astype('i')
    target = np.clip(target, np.maximum(lo, -2*hi), np.minimum(hi, -2*lo))
    first, last = pair(x[:, 0], x[:, 3], 2*target)
    second, third = pair(x[:, 1], x[:, 2], -target)
    delta = np.stack([first, second, third, last], axis=1).reshape(offsets.shape)
    return (observation+delta[..., None]).astype('uint8')

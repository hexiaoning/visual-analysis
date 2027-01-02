"""Limit generated texture in parallax proposals."""
import cv2
import numpy as np

from portrait_display_probes_1115 import gray, byte

def constrained(raw, proposal, valid):
    """Limit generated texture to measured local band power before compositing."""
    if (raw.shape != (512, 512, 3) or proposal.shape != raw.shape or
            raw.dtype != np.uint8 or proposal.dtype != np.uint8 or
            valid.shape != raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError('invalid input')
    a, b = gray(raw), gray(proposal)
    def smooth(q, s):
        return cv2.GaussianBlur(q, (0, 0), s)
    def power(q):
        return cv2.boxFilter(q*q, -1, (41, 41))
    delta = np.zeros_like(a)
    for s in (1.4, 3.2, 7., 14.):
        u, v = smooth(a, s), smooth(b, s)
        measured, generated = a-u, b-v
        gain = np.sqrt((power(measured)+.01)/(power(generated)+.01))
        delta += .46*generated*np.minimum(1., gain)-.28*measured
        a, b = u, v
    return byte(raw.astype('f')+(delta*(valid >= .999))[..., None])
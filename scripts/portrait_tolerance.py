"""Bounded luminance corrections shared across a four-frame exposure."""
import cv2
import numpy as np


def relax(sequence, desired, budget=3):
    """Keep temporal contrasts intact while restoring shared spatial detail.

    Each nonoverlapping 32x32 tile has an absolute luminance error budget
    relative to the supplied sequence. Subtract one common threshold per
    tile until the rounded update fits. No overflow or channel clipping.
    """
    if (sequence.shape != (4, 512, 512, 3) or sequence.dtype != np.uint8
            or desired.shape != (512, 512) or not np.isfinite(desired).all()
            or type(budget) is not int or not 0 <= budget <= 255):
        raise ValueError("Invalid BGR8 sequence, desired detail or budget")
    lo = -sequence.min(axis=(0, 3)).astype(np.int16)
    hi = 255 - sequence.max(axis=(0, 3)).astype(np.int16)
    residual = np.rint(np.clip(desired, lo, hi)).astype(np.int16)
    tiles = np.abs(residual).reshape(16, 32, 16, 32)
    left = np.full((16, 1, 16, 1), -1, np.int16)
    right = tiles.max(axis=(1, 3), keepdims=True)
    for _ in range(8):
        mid = np.maximum((left+right)//2, 0)
        cost = np.maximum(tiles-mid, 0).sum(axis=(1, 3), keepdims=True)
        too_large = cost > budget*1024
        left = np.where(too_large, mid, left)
        right = np.where(too_large, right, mid)
    amplitude = np.maximum(tiles-right, 0).reshape(512, 512)
    correction = np.sign(residual)*amplitude
    return (sequence+correction[..., None]).astype(np.uint8)


def common_detail(raw, predictions, transported):
    """Estimate detail supported by the image or by the motion model."""
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8
            or predictions.shape != (4, 512, 512) or transported.shape != predictions.shape
            or not np.isfinite(predictions).all() or not np.isfinite(transported).all()):
        raise ValueError("Expected one BGR8 image and four finite planes per stack")

    def mean(a):
        return np.average(a, axis=0, weights=[1, 2, 2, 1]).astype(np.float32)

    def smooth(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    observed = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    restored = mean(predictions)
    missing = restored-observed
    prior = mean(transported)
    band = restored-smooth(restored, 2.)
    cross = smooth(band*prior, 5.)
    norm = np.sqrt((smooth(band*band, 5.)+1.)*(smooth(prior*prior, 5.)+1.))
    agreement = np.clip(cross/norm, 0., 1.)
    return missing + agreement*prior + (1.-agreement)*band

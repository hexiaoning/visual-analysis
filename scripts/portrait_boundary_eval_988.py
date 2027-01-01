"""Diagnostic for strong boundary location and polarity. Never used by prediction."""
import cv2
import numpy as np


def edges(pic, mask):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or mask.shape != pic.shape[:2]:
        raise ValueError("Expected BGR image and aligned mask")
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.GaussianBlur(gray, (15, 15), 1.6)
    x, z = [cv2.Sobel(y, -1, j, 1-j) for j in (1, 0)]
    length = np.hypot(x, z)
    support = mask.astype(bool)
    if not support.any():
        raise ValueError("Missing facial region")
    high = (length >= max(4., np.quantile(length[support], .90))) & support
    return np.stack([x, z], -1)*(high/np.maximum(length, 1.e-6))[..., None]


def overlap(prediction, target):
    """Return precision and recall within two pixels and 30 degrees."""
    if prediction.shape != (512, 512, 2) or target.shape != prediction.shape:
        raise ValueError("Expected aligned gradient fields")

    def fraction(a, b):
        y, x = np.nonzero(np.any(a, axis=2))
        if not len(x):
            return 0.
        padded = np.pad(b, ((2, 2), (2, 2), (0, 0)))
        accepted = np.zeros(len(x), bool)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx*dx+dy*dy <= 4:
                    match = (a[y, x]*padded[y+2+dy, x+2+dx]).sum(1)
                    accepted |= match >= .8660254
        return float(accepted.mean())
    return fraction(prediction, target), fraction(target, prediction)
"""Mix two aligned single-image predictions across a low-disagreement seam."""
import cv2
import numpy as np


def upper_weight(first, second):
    """Locate a continuous seam below the eyes of an aligned 512px face."""
    for image in (first, second):
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected 512px BGR8 images")
    diff = cv2.absdiff(first, second).astype(np.float32).mean(axis=2)
    costs = cv2.GaussianBlur(diff, (0, 0), 5.)[265:296].copy()
    rows = np.arange(len(costs))
    costs += (.02 * (rows - 15)**2)[:, None]
    back = np.zeros_like(costs, dtype=np.int32)
    for x in range(1, 512):
        last = np.pad(costs[:, x-1], 1, constant_values=np.inf)
        paths = np.stack([last[1:-1], last[:-2] + .5, last[2:] + .5])
        back[:, x] = rows + np.choose(paths.argmin(0), (0, -1, 1))
        costs[:, x] += paths.min(0)
    seam = np.empty(512, np.int32)
    seam[-1] = costs[:, -1].argmin()
    for x in range(511, 0, -1):
        seam[x-1] = back[seam[x], x]
    t = np.clip((seam + 265 + 12 - np.arange(512)[:, None])/24., 0., 1.)
    return (t*t*(3.-2.*t)).astype(np.float32)[:, :, None]


def crossed(first, second):
    """Return both combinations. Caller must reproject onto the observation."""
    w = upper_weight(first, second)
    mix = np.rint(first*w + second*(1.-w)).astype(np.uint8)
    other = first.astype(np.int16) + second - mix
    return mix, other.astype(np.uint8)

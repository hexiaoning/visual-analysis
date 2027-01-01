"""Match interchangeable output channels across rotations of one observation."""
from itertools import permutations

import numpy as np


def match_rotations(views):
    """Keep the shared estimate fixed; match other channels by residual distance."""
    if (views.ndim != 4 or views.shape[:2] != (4, 5) or min(views.shape[2:]) < 32
            or views.dtype != np.float32 or not np.isfinite(views).all()):
        raise ValueError("Expected four inverse-rotated sets of five luma estimates")
    h, w = views.shape[2:]
    region = views[:, :, h//4:7*h//8:2, w//4:3*w//4:2]
    residual = region[:, 1:]-region[:, :1]
    result = [views[0]]
    for i in range(1, 4):
        errors = np.abs(residual[0, :, None]-residual[i, None]).mean(axis=(-1, -2))
        assignment = min(permutations(range(4)), key=lambda p: sum(
            errors[j, k] for j, k in enumerate(p)))
        result.append(views[i, [0]+[j+1 for j in assignment]])
    result = np.stack(result)
    return result.mean(0), np.abs(result-result.mean(0)).mean(axis=(0, 2, 3))


def restore_contrast(views):
    """Raise fine and medium luma contrast with a bounded common correction."""
    import cv2
    if (views.ndim != 4 or views.shape[-1] != 3 or views.dtype != np.uint8
            or not len(views) or min(views.shape[1:3]) < 16):
        raise ValueError("Expected BGR8 portraits")
    out = np.empty_like(views)
    for j, image in enumerate(views):
        y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
        delta = .30*(y-cv2.GaussianBlur(y, (0, 0), 2.5))
        out[j] = np.rint(image+delta.clip(-16, 16)[..., None]).clip(0, 255)
    return out

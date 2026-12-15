"""Approximate a varying four-corner blur by overlapping stationary inversions."""
import cv2
import numpy as np

from portrait_context_pair import predict


def regional_kernels(corners, shape, count=5):
    """Yield local kernels and bilinear blending weights forming a partition of unity."""
    corners = np.asarray(corners, np.float64)
    if (corners.ndim != 3 or len(corners) != 4 or not all(d % 2 for d in corners.shape[1:])
            or not np.isfinite(corners).all() or corners.min() < 0
            or np.any(corners.sum(axis=(1, 2)) <= 0)):
        raise ValueError("Expected four odd, positive-mass camera kernels")
    if (len(shape) != 2 or not isinstance(count, int) or not 2 <= count <= min(shape)):
        raise ValueError("Invalid interpolation grid")
    corners = corners / corners.sum(axis=(1, 2), keepdims=True)
    h, w = shape
    u = cv2.GaussianBlur(np.tile(np.linspace(0., 1., w, dtype=np.float32), (h, 1)),
                         (0, 0), max(1., w/42)).clip(0., 1.)
    v = cv2.GaussianBlur(np.tile(np.linspace(0., 1., h, dtype=np.float32)[:, None], (1, w)),
                         (0, 0), max(1., h/42)).clip(0., 1.)
    for row in range(count):
        y = row / (count-1)
        wy = np.maximum(0., 1.-np.abs((count-1)*v-row))
        for col in range(count):
            x = col / (count-1)
            wx = np.maximum(0., 1.-np.abs((count-1)*u-col))
            coeff = np.array([(1-y)*(1-x), (1-y)*x, y*(1-x), y*x])
            kernel = np.tensordot(coeff, corners, axes=1)
            yield kernel, (wx * wy)[..., None]


def local_estimates(raw, corners, weights, count=5):
    result = np.zeros((2, *raw.shape), dtype=np.float64)
    for kernel, blend in regional_kernels(corners, raw.shape[:2], count):
        result += blend * predict(raw, kernel, weights)
    return result

"""Reference-free measures for comparing exact-replay portrait proposals."""

from numbers import Integral

import cv2
import numpy as np

from portrait_embedding_cover import weighted_facility_cover


def block_boundary_excess(image, block):
    """Measure bright and dark jumps on sampling boundaries versus their neighbors."""
    photo = np.asarray(image)
    if (photo.ndim != 3 or not all(photo.shape[:2]) or photo.shape[-1] != 3 or photo.dtype != np.uint8
            or isinstance(block, bool) or not isinstance(block, Integral) or block < 3
            or any(size % block for size in photo.shape[:2])):
        raise ValueError("Expected a block-aligned BGR8 image and a block size of at least three")
    luminance = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.int16)
    excess = []
    for axis in (0, 1):
        delta = np.abs(np.diff(luminance, axis=axis))
        edges = np.arange(block - 1, delta.shape[axis] - 1, block)
        if len(edges):
            center = delta.take(edges, axis=axis).mean()
            nearby = (delta.take(edges - 1, axis=axis).mean() + delta.take(edges + 1, axis=axis).mean()) * .5
            excess.append(float(max(0., (center - nearby) / (nearby + 1.))))
    return max(excess, default=0.)


def landmark_view_instability(points):
    """Measure reproducibility after removing the declared change of image coordinates."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (98, 2) or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected two or more aligned views of 98 finite face landmarks")
    average = values.mean(axis=0)
    scale = max(1., float(np.linalg.norm(average[60:68].mean(axis=0) - average[68:76].mean(axis=0))))
    scatter = np.square(values[:, 33:] - average[33:]).sum(axis=-1).mean()
    return float(np.sqrt(scatter) / scale)


def quality_weighted_cover(distances, quality, lineage, budget, *, initial=()):
    """Cover a measured proposal bank with equal total mass per source lineage."""
    distances, quality = np.asarray(distances, dtype=np.float64), np.asarray(quality, dtype=np.float64)
    lineage = np.asarray(lineage)
    if (distances.ndim != 2 or not len(distances) or distances.shape[0] != distances.shape[1]
            or quality.shape != (len(distances),) or lineage.shape != quality.shape
            or not np.isfinite(distances).all() or np.any(distances < 0.)
            or not np.isfinite(quality).all() or np.any(quality <= 0.) or np.any(quality > 1.)):
        raise ValueError("Expected a square distance matrix and positive unit qualities with one lineage per row")
    _, labels, counts = np.unique(lineage, return_inverse=True, return_counts=True)
    weights = 1. / counts[labels]
    affinity = np.exp(-distances) * quality[:, None]
    return weighted_facility_cover(affinity, weights, budget, initial=initial)

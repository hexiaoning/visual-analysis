"""Measure local changes unexplained by sharpening a common observation."""
import cv2
import numpy as np


REGIONS = ((195, 238), (317, 238), (256, 302), (256, 368))


def describe(picture, baseline):
    """Represent detail relative to the same input-only reconstruction."""
    for image in (picture, baseline):
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected 512x512 BGR8 images")
    delta = cv2.cvtColor(picture.astype(np.float32) - baseline, cv2.COLOR_BGR2GRAY)
    crop = delta[160:442, 108:404]
    layers = np.stack([cv2.GaussianBlur(crop, (0, 0), sigma)
                       for sigma in (1., 1.5, 2.4, 3.8, 6.)], axis=-1)
    patches = []
    for x, y in REGIONS:
        u, v = x - 108, y - 160
        patch = layers[v-34:v+35, u-50:u+51, :].reshape(-1, 5)
        patches.append(patch - patch.mean(axis=0))
    return np.stack(patches)


def _error(x, y):
    # Fit a spatially invariant blur/sharpening filter in each feature area.
    # The ridge term prevents large cancelling coefficients on smooth inputs.
    src = x.astype(np.float64)
    target = y[:, :, 0:1].astype(np.float64)
    trans = src.transpose(0, 2, 1)
    gram = trans @ src
    weights = np.linalg.solve(gram + np.eye(5)*src.shape[1]*.04, trans @ target)
    residual = target - src @ weights
    return np.sqrt(np.mean(residual**2, axis=(1, 2)))


def unexplained(first, second):
    """Symmetric RMS in gray levels. A one-way loss of detail is insufficient."""
    if first.shape != (4, 6969, 5) or second.shape != first.shape:
        raise ValueError("Expected two facial detail descriptors")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid detail descriptor")
    return np.minimum(_error(first, second), _error(second, first))


def distinct_detail(first, second):
    """Additional veto after alignment, replay and global duplicate checks.

    Require at least two regions with 2 gray levels of unexplained RMS.
    This experimental threshold is for aligned 512px crops, not confidence.
    """
    return np.count_nonzero(unexplained(first, second) >= 2.) >= 2
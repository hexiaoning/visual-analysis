"""Use a fixed camera observation to propose bounded edits to RGB skip features."""

import cv2
import numpy as np


def replay_skip_directions(observation, means, gain, frame, *, image_size=512, feature_size=32, amplitude=.42):
    """Return two RGB CHW edits, one achromatic and one isoluminant.

    The frame maps aligned image coordinates into the unposed generator image.
    Each edit is capped independently in the generator's normalized RGB units.
    A saturated sensor code only pushes the image when its finite bound fails.
    """
    observed = np.asarray(observation)
    source = np.asarray(means, dtype=np.float32)
    affine = np.asarray(frame, dtype=np.float64)
    if (observed.ndim != 3 or observed.shape[-1] != 3 or not observed.size or observed.dtype != np.uint8
            or source.shape != observed.shape or not np.isfinite(source).all()
            or np.any((source < 0.) | (source > 255.)) or affine.shape != (2, 3) or not np.isfinite(affine).all()
            or not np.isfinite(gain) or gain <= 0. or not np.isfinite(amplitude) or not 0. < amplitude <= 1.
            or type(image_size) is not int or type(feature_size) is not int or not 0 < feature_size <= image_size):
        raise ValueError("Expected a positive camera gain, paired RGB observations and a bounded feature grid")
    camera = source * gain
    low = np.where(observed == 0, -np.inf, observed - .5)
    high = np.where(observed == 255, np.inf, observed + .5)
    residual = np.clip((np.clip(camera, low, high)-camera) / (gain * 127.5), -4., 4.).astype(np.float32)
    full = cv2.resize(residual, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    warped = cv2.warpAffine(full, affine, (image_size, image_size), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    reduced = cv2.resize(warped, (feature_size, feature_size), interpolation=cv2.INTER_AREA)
    reduced = cv2.GaussianBlur(reduced, (0, 0), .85, borderType=cv2.BORDER_REPLICATE)
    y = (reduced @ np.array([.114, .587, .299], np.float32))[..., None]
    neutral = np.repeat(y, 3, axis=2)
    options = np.stack((neutral, reduced-neutral))
    maximum = np.abs(options).max(axis=(1, 2, 3), keepdims=True)
    bounded = options * np.minimum(1., amplitude / np.maximum(maximum, 1.e-12))
    return np.ascontiguousarray(bounded[..., ::-1].transpose(0, 3, 1, 2), dtype=np.float32)

"""Condition the geometry of a generator proposal while retaining its style residual."""

import numpy as np

from portrait_latent_posterior import adapt_latent_anchors


_PROFILE_PARTS = (slice(60, 68), slice(68, 76), slice(51, 60), slice(76, 96))


def landmark_style_features(landmarks):
    """Describe facial geometry in a frame defined by the two eye centers."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] != (98, 2) or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected a batch of finite 98-point facial landmarks')
    left = points[:, 60:68].mean(axis=1)
    right = points[:, 68:76].mean(axis=1)
    center = (left + right) * .5
    axis = right - left
    separation = np.linalg.norm(axis, axis=1, keepdims=True)
    major = np.where(separation >= 1., axis / np.maximum(separation, 1.), [1., 0.])
    minor = np.column_stack((-major[:, 1], major[:, 0]))
    transform = np.stack((major, minor), axis=-1).astype(np.float32)
    normalized = ((points - center[:, None]) @ transform) / np.maximum(separation[:, None], 20.)
    return np.clip(normalized, -4., 4.).reshape(len(points), -1)


def landmark_part_descriptors(landmarks, *, reflected=False):
    """Describe regional profiles by their moments in the eye-aligned frame.

    The profiles for the left eye, right eye, nose and mouth record their
    centers, spreads and signed square root of the xy covariance. Reflection
    swaps the eye profiles and reverses the horizontal axis in that frame.
    """
    normalized = landmark_style_features(landmarks).reshape(-1, 98, 2)
    descriptors = []
    for part in _PROFILE_PARTS:
        points = normalized[:, part]
        mean = points.mean(axis=1)
        centered = points - mean[:, None]
        variance = np.square(centered).mean(axis=1)
        cross = (centered[..., 0] * centered[..., 1]).mean(axis=1)
        descriptors.append(np.column_stack((mean, np.sqrt(variance), np.sign(cross) * np.sqrt(abs(cross)))))
    result = np.stack(descriptors, axis=1)
    if reflected:
        result = result[:, [1, 0, 2, 3]]
        result[..., [0, 4]] *= -1.
    return result


def steer_portrait_styles(styles, origin, target, layer_weights, *, strength, max_rms):
    """Apply the same bounded geometry correction with different strength by generator layer."""
    values = np.asarray(styles, dtype=np.float32)
    original = np.asarray(origin, dtype=np.float32)
    requested = np.asarray(target, dtype=np.float32)
    layers = np.asarray(layer_weights, dtype=np.float32)
    if (values.ndim != 3 or not len(values) or not values.shape[1] or not values.shape[2]
            or original.shape != (len(values), values.shape[2]) or requested.shape != original.shape
            or not np.isfinite(values).all() or layers.shape != (values.shape[1],)
            or not np.isfinite(layers).all() or np.any(layers < 0.) or np.any(layers > 1.)):
        raise ValueError('Expected layered style batches, paired forecasts and layer weights in [0, 1]')
    # Comparing each pair in its own geometric frame preserves the source's
    # learned residual. The first layer supplies an anchor for the shared move.
    changes = []
    for w, prior, future in zip(values[:, 0], original, requested, strict=True):
        moved = adapt_latent_anchors(w[None], prior[None], future, strength=strength, max_rms=max_rms)[0]
        changes.append(moved - w)
    return values + np.stack(changes)[:, None] * layers[None, :, None]

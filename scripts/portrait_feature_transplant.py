"""Align and blend local activations inside a portrait generator."""

import cv2
import numpy as np


def feature_grid_transform(transform, image_size, grid_size):
    """Convert an image-space affine map into a feature grid's pixel coordinates."""
    affine = np.asarray(transform, dtype=np.float64)
    full = np.asarray(image_size, dtype=np.float64)
    small = np.asarray(grid_size, dtype=np.float64)
    if (affine.shape != (2, 3) or not np.isfinite(affine).all() or full.shape != (2,) or small.shape != (2,)
            or not np.isfinite(full).all() or not np.isfinite(small).all() or np.any(full <= 0.) or np.any(small <= 0.)):
        raise ValueError("Expected a finite affine map and positive (width, height) sizes")
    ratio = small / full
    origin = (ratio - 1.) * .5
    linear = affine[:, :2] * (ratio[:, None] / ratio[None, :])
    return np.column_stack((linear, ratio * affine[:, 2] + origin - linear @ origin))


def transplant_activations(anchor, donor, mask, transform, *, strength=1., match_moments=True):
    """Mix a feathered donor patch into CHW activations, leaving the exterior exact."""
    base = np.asarray(anchor, dtype=np.float32)
    new = np.asarray(donor, dtype=np.float32)
    blend = np.asarray(mask, dtype=np.float32)
    frame = np.asarray(transform, dtype=np.float64)
    if (base.ndim != 3 or not all(base.shape) or new.shape != base.shape or blend.shape != base.shape[1:]
            or frame.shape != (2, 3) or not all(np.isfinite(x).all() for x in (base, new, blend, frame))
            or np.any((blend < 0.) | (blend > 1.)) or not np.isfinite(strength) or not 0. <= strength <= 1.
            or not isinstance(match_moments, (bool, np.bool_))):
        raise ValueError("Expected matching CHW activations and a finite affine map with unit weights")
    edited = base.copy()
    yy, xx = np.nonzero(blend)
    if not len(yy) or strength == 0.:
        return edited
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    local = frame.copy()
    local[:, 2] -= (x0, y0)
    mix = blend[y0:y1, x0:x1]
    transition = mix * (1. - mix)
    if not transition.any():
        transition = mix.copy()
    transition /= transition.sum()

    # OpenCV operates on HWC. Tiling avoids its channel-count limits while
    # keeping the donor warp and the moment match independent by channel.
    for start in range(0, len(base), 32):
        channels = slice(start, start + 32)
        source = np.ascontiguousarray(new[channels].transpose(1, 2, 0))
        warped = cv2.warpAffine(source, local, (x1-x0, y1-y0), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE).reshape(y1-y0, x1-x0, -1)
        moved = warped.transpose(2, 0, 1)
        patch = base[channels, y0:y1, x0:x1]
        if match_moments:
            center = (patch * transition).sum(axis=(1, 2), keepdims=True)
            donor_center = (moved * transition).sum(axis=(1, 2), keepdims=True)
            target_variance = (np.square(patch - center) * transition).sum(axis=(1, 2), keepdims=True)
            donor_residual = moved - donor_center
            donor_variance = (np.square(donor_residual) * transition).sum(axis=(1, 2), keepdims=True)
            scale = np.clip(np.sqrt((target_variance + 1.e-6) / (donor_variance + 1.e-6)), .67, 1.5)
            moved = center + scale * donor_residual
        target = edited[channels, y0:y1, x0:x1]
        valid = mix > 0.
        target[:, valid] = (patch + (moved - patch) * (strength * mix))[:, valid]
    return edited

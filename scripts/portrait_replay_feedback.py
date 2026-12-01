"""Compensate measured facial-part motion before exact camera replay."""

import cv2
import numpy as np

from portrait_part_transplant import part_similarity


PARTS = (slice(60, 68), slice(68, 76), slice(51, 60), slice(76, 96))
PART_WEIGHTS = np.array([1., 1., .55, .85], np.float32)


def compensation_field(shape, observed, desired, masks, *, strength, translation_limit=9.):
    """Return a bounded inverse displacement for soft local similarity changes."""
    source = np.asarray(observed, dtype=np.float32)
    target = np.asarray(desired, dtype=np.float32)
    support = np.asarray(masks, dtype=np.float32)
    if (len(shape) != 2 or min(shape) < 2 or source.shape != target.shape or source.ndim != 2
            or source.shape[0] < 96 or source.shape[1] != 2 or not np.isfinite(source).all()
            or not np.isfinite(target).all() or support.shape != (len(PARTS), *shape)
            or not np.isfinite(support).all() or np.any((support < 0.) | (support > 1.))
            or not np.isfinite(strength) or not 0. <= strength <= 1.5
            or not np.isfinite(translation_limit) or not 0. < translation_limit <= 32.):
        raise ValueError("Expected finite face landmarks, unit part masks and a bounded compensation")
    y, x = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    delta = np.zeros((*shape, 2), dtype=np.float32)
    for part, mask in zip(PARTS, support, strict=True):
        before, after = source[part], target[part]
        center = before.mean(axis=0)
        move = after.mean(axis=0)-center
        move *= min(1., translation_limit/max(1.e-8, float(np.linalg.norm(move))))
        try:
            matrix = part_similarity(before, after)[:, :2]
        except ValueError:
            matrix = np.eye(2)
        size = np.clip(np.hypot(matrix[0, 0], matrix[1, 0]), .88, 1.12)**strength
        turn = np.clip(np.arctan2(matrix[1, 0], matrix[0, 0]), -np.pi/25, np.pi/25)*strength
        cosine, sine = np.cos(turn)/size, np.sin(turn)/size
        destination = center + strength*move
        r, s = x-destination[0], y-destination[1]
        delta[..., 0] += mask*(center[0] + cosine*r + sine*s-x)
        delta[..., 1] += mask*(center[1] - sine*r + cosine*s-y)
    delta /= np.maximum(1., support.sum(axis=0))[..., None]
    dy, dx = np.gradient(delta, axis=(0, 1))
    rate = np.sqrt((dx**2+dy**2).sum(axis=2)).max()
    delta *= min(1., .54/max(1.e-8, float(rate)))
    return delta


def remap_compensation(image, field, *, interpolation=cv2.INTER_CUBIC, opencl=False):
    """Resample an image with an inverse compensation field."""
    raster = np.asarray(image)
    move = np.asarray(field, dtype=np.float32)
    if (raster.ndim not in (2, 3) or not raster.size
            or move.shape != (*raster.shape[:2], 2) or not np.isfinite(move).all()):
        raise ValueError("Expected a raster and matching finite xy displacements")
    y, x = np.mgrid[:raster.shape[0], :raster.shape[1]].astype(np.float32)
    arrays = [raster, x+move[..., 0], y+move[..., 1]]
    if opencl:
        if interpolation != cv2.INTER_LINEAR:
            raise ValueError("OpenCL compensation requires linear interpolation")
        if not cv2.ocl.useOpenCL():
            raise RuntimeError("OpenCL resampling is unavailable")
        arrays = [cv2.UMat(item) for item in arrays]
    output = cv2.remap(*arrays, interpolation, borderMode=cv2.BORDER_REPLICATE)
    return output.get() if opencl else output


def facial_displacement(left, right):
    """Measure local landmark displacement in the common output raster."""
    difference = np.asarray(right)-np.asarray(left)
    return np.asarray([np.sqrt(np.sum(difference[region]**2, axis=1).mean()) for region in PARTS])

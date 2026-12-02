"""Change the input framing of a restorer and return to the observation grid."""

import cv2
import numpy as np

from portrait_thumbnail_registration import similarity_affine


# Translations follow similarity_affine's 16-pixel grid convention.
RESTORATION_FRAMES = {
    "wide": (-.375, .125, 0., .86),
    "tight": (.25, -.125, 0., 1.16),
    "shifted": (.5, -.375, 0., 1.),
}


def eye_aligned_frame(source, target, *, max_shift=24., max_angle=6., scale_bounds=(.86, 1.16)):
    """Put measured eye centers near a canonical pair using a bounded 512px frame."""
    before, after = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    scales = np.asarray(scale_bounds, dtype=np.float64)
    if (before.shape != (2, 2) or after.shape != (2, 2)
            or not np.isfinite(before).all() or not np.isfinite(after).all()
            or scales.shape != (2,) or not np.isfinite(scales).all() or not 0. < scales[0] <= scales[1]
            or not np.isfinite(max_shift) or max_shift < 0. or not np.isfinite(max_angle) or not 0. <= max_angle <= 180.):
        raise ValueError("Expected two pairs of finite eye centers and valid framing bounds")
    direction = before[1] - before[0]
    desired = after[1] - after[0]
    span, desired_span = np.linalg.norm(direction), np.linalg.norm(desired)
    if min(span, desired_span) < 1.:
        raise ValueError("Each pair must define a visible eye axis")
    turn = np.degrees(np.arctan2(direction[1], direction[0]) - np.arctan2(desired[1], desired[0]))
    turn = float(np.clip((turn + 180.) % 360. - 180., -max_angle, max_angle))
    scale = float(np.clip(desired_span / span, *scales))
    matrix = similarity_affine(512, (0., 0., turn, scale))
    delta = after.mean(axis=0) - (matrix[:, :2] @ before.mean(axis=0) + matrix[:, 2])
    length = float(np.linalg.norm(delta))
    if length > max_shift:
        delta *= max_shift / length
    return float(delta[0] / 32.), float(delta[1] / 32.), turn, scale


def frame_restoration_input(pixels, transform):
    image = np.asarray(pixels)
    state = np.asarray(transform, dtype=np.float64)
    if (image.ndim != 3 or image.shape[:2] != (512, 512) or image.shape[2] != 3 or image.dtype != np.uint8
            or state.shape != (4,) or not np.isfinite(state).all() or state[3] <= 0):
        raise ValueError("Expected a 512-pixel BGR8 frame and a finite similarity transform")
    matrix = similarity_affine(len(image), state)
    framed = cv2.warpAffine(image, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
    return framed, matrix


def unframe_restoration(pixels, matrix, fallback):
    """Return to original coordinates and use the fallback beyond supported pixels."""
    image, base = np.asarray(pixels), np.asarray(fallback)
    transform = np.asarray(matrix, dtype=np.float64)
    if (image.shape != (512, 512, 3) or base.shape != image.shape or image.dtype != np.uint8
            or base.dtype != np.uint8 or transform.shape != (2, 3) or not np.isfinite(transform).all()
            or abs(np.linalg.det(transform[:, :2])) < 1.e-8):
        raise ValueError("Expected matching BGR8 restoration and fallback with an invertible frame")
    y, x = np.ogrid[:512, :512]
    u = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2]
    v = transform[1, 0] * x + transform[1, 1] * y + transform[1, 2]
    distance = np.minimum(np.minimum(u, 511 - u), np.minimum(v, 511 - v))
    alpha = np.clip(distance / 18., 0, 1).astype(np.float32)
    alpha = (alpha * alpha * (3 - 2 * alpha))[..., None]
    original = cv2.warpAffine(image, transform, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return np.rint(original * alpha + base * (1 - alpha)).astype(np.uint8)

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

"""Describe paired eye and lower-face evidence on a coarse portrait grid."""

import cv2
import numpy as np

from portrait_thumbnail_registration import shape_descriptors


PARTS = {"eyes": (0.16, 0.26, 0.84, 0.56), "lower": (0.22, 0.49, 0.78, 0.85)}
_LUMA = np.array([.114, .587, .299], dtype=np.float32)


def paired_part_features(images, part):
    """Describe the same region of aligned clear and degraded BGR8 images."""
    images = np.asarray(images)
    if (images.ndim != 4 or images.shape[1] not in (16, 32)
            or images.shape[1] != images.shape[2] or images.shape[-1] != 3
            or not len(images) or images.dtype != np.uint8 or part not in PARTS):
        raise ValueError("Expected a known facial part and a batch of aligned 16px or 32px BGR8 images")
    side = images.shape[1]
    x0, y0, x1, y1 = [round(position * side) for position in PARTS[part]]
    region = np.stack([cv2.resize(image[y0:y1, x0:x1], (12, 8), interpolation=cv2.INTER_LINEAR)
                       for image in images]).astype(np.float32) / 255.
    whole = images.astype(np.float32) / 255.
    light = region @ _LUMA
    whole_luma = whole @ _LUMA
    shape = shape_descriptors(light, np.ones(light.shape[1:], dtype=np.float32))
    # The fixed facial box also supplies relative tonal evidence for glass
    # lenses, teeth and other broad structures that can survive sensor blur.
    shape[np.ptp(light, axis=(1, 2)) == 0.] = 0.
    relative = light - whole_luma.mean(axis=(1, 2), dtype=np.float64, keepdims=True)
    chroma = region[..., (0, 2)] - region[..., 1:2]
    broad = np.stack([cv2.resize(patch, (6, 4), interpolation=cv2.INTER_AREA)
                      for patch in chroma])
    return np.column_stack((shape, relative.reshape(len(region), -1),
                            broad.reshape(len(region), -1)))

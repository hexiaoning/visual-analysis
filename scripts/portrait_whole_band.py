"""Features and rendering for a signed, whole-face brightness band predictor."""

import cv2
import numpy as np


def observation_features(observation):
    """Build exposure interval features using only an aligned observation."""
    raw = np.asarray(observation)
    if raw.dtype != np.uint8 or raw.shape not in ((16, 16, 3), (32, 32, 3)):
        raise ValueError("Expected a 16px or 32px square BGR8 observation")
    gain = max(.03, float(raw.mean()) / 96., (float(raw.max()) - .5) / 255.)
    lower = np.clip((raw.astype(np.float32) - .5) / (255. * gain), 0., 1.)
    upper = np.clip((raw.astype(np.float32) + .5) / (255. * gain), 0., 1.)
    upper[raw == 255] = 1.
    features = cv2.resize(np.concatenate((lower, upper), axis=2), (32, 32), interpolation=cv2.INTER_LINEAR)
    coordinates = np.linspace(-1., 1., 32, dtype=np.float32)
    x, y = np.meshgrid(coordinates, coordinates)
    size_code = np.full((32, 32), raw.shape[0] / 32., dtype=np.float32)
    return np.ascontiguousarray(np.dstack((features, x, y, size_code)).transpose(2, 0, 1))


def brightness_band(image):
    """Measure the signed brightness band at a fixed 128px sampling grid."""
    value = np.asarray(image)
    if value.dtype != np.uint8 or value.shape != (512, 512, 3):
        raise ValueError("Expected an aligned 512px BGR8 portrait")
    gray = cv2.cvtColor(value.astype(np.float32) / 255., cv2.COLOR_BGR2GRAY)
    sample = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    return sample - cv2.GaussianBlur(sample, (0, 0), 2.5)


def add_brightness_band(image, residual, mask, *, strength=1.):
    """Add a signed 128px residual without replacing the anchor's texture."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.shape != (512, 512, 3):
        raise ValueError("Expected an aligned 512px BGR8 portrait")
    residual = np.asarray(residual, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if residual.shape != (128, 128) or not np.isfinite(residual).all():
        raise ValueError("Expected a finite 128px brightness residual")
    if mask.shape != image.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError("Expected a portrait-sized mask with weights in [0, 1]")
    if not 0 <= strength <= 1:
        raise ValueError("Band replacement strength must be in [0, 1]")
    change = cv2.resize(residual, (512, 512), interpolation=cv2.INTER_CUBIC) * (255. * strength) * mask
    return np.clip(np.floor(image.astype(np.float32) + change[:, :, None] + .5), 0, 255).astype(np.uint8)


def replace_brightness_band(image, predicted, mask, *, strength=1.):
    """Replace the measured band within a weighted region before exact replay projection."""
    predicted = np.asarray(predicted, dtype=np.float32)
    if predicted.shape != (128, 128):
        raise ValueError("Expected a finite 128px brightness band")
    return add_brightness_band(image, predicted-brightness_band(image), mask, strength=strength)

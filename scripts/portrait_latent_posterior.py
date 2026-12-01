"""Learn how to move portrait generator styles from paired sensor observations."""

import numpy as np


def observation_fingerprints(images):
    """Separate contrast-normalized structure, color, and exposure information."""
    images = np.asarray(images)
    if (images.ndim != 4 or images.shape[1] != images.shape[2] or images.shape[1] not in (16, 32)
            or images.shape[3] != 3 or not images.size or images.dtype != np.uint8):
        raise ValueError('Expected a batch of 16 or 32 pixel square BGR8 observations')
    side = images.shape[1]
    pixels = images.astype(np.float32) / 255.
    spatial = (np.arange(side, dtype=np.float32) + .5) / side
    cosine = np.cos(np.pi * np.arange(8, dtype=np.float32)[:, None] * spatial) * (2. ** .5 / side)
    cosine[0] /= 2. ** .5
    luma = pixels @ np.array([.114, .587, .299], dtype=np.float32)
    intensity = luma.mean(axis=(1, 2))
    contrast = luma.std(axis=(1, 2))
    normalized = (luma - intensity[:, None, None]) / np.maximum(.06, contrast[:, None, None])
    structure = (cosine @ normalized @ cosine.T).reshape(len(pixels), -1)[:, 1:]

    # Clipped color carries little chromatic evidence. Keep its fraction separately.
    visibility = np.sum((images > 4) & (images < 251), axis=-1, dtype=np.float32) / 3.
    color = (pixels[..., (0, 2)] - pixels[..., 1:2]) / np.maximum(.12, pixels.sum(axis=-1, keepdims=True))
    chroma = [
        (cosine[:4] @ (channel * visibility) @ cosine[:4].T).reshape(len(pixels), -1)
        for channel in (color[..., 0], color[..., 1])
    ]
    dark = (images <= 4).mean(axis=(1, 2, 3), dtype=np.float32)
    bright = (images >= 251).mean(axis=(1, 2, 3), dtype=np.float32)
    return np.column_stack((structure, *chroma, intensity, contrast, dark, bright))


def fit_conditional_latent(features, latents, penalty):
    """Fit a regularized affine predictor to blurred and clear style pairs."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(latents, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not x.size or not y.size
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError('Expected finite paired features and latents and a positive penalty')
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1.e-3)
    standardized = (x - center) / scale
    target_mean = y.mean(axis=0)
    normal = standardized.T @ standardized / len(x) + penalty * np.eye(x.shape[1])
    slope = np.linalg.solve(normal, standardized.T @ (y - target_mean) / len(x)) / scale[:, None]
    intercept = target_mean - center @ slope
    return intercept.astype(np.float32), slope.astype(np.float32)


def adapt_latent_anchors(anchors, anchor_predictions, query_prediction, *, strength, max_rms):
    """Preserve each anchor's residual style while adjusting its expected visible features."""
    bank = np.asarray(anchors, dtype=np.float32)
    origin = np.asarray(anchor_predictions, dtype=np.float32)
    target = np.asarray(query_prediction, dtype=np.float32)
    if (bank.ndim != 2 or not bank.size or origin.shape != bank.shape or target.shape != bank.shape[1:]
            or not np.isfinite(bank).all() or not np.isfinite(origin).all() or not np.isfinite(target).all()
            or not np.isfinite(strength) or strength < 0 or not np.isfinite(max_rms) or max_rms <= 0):
        raise ValueError('Expected finite latent pairs, nonnegative strength, and a positive movement bound')
    delta = (target - origin) * strength
    rms = np.sqrt(np.mean(np.square(delta), axis=1, keepdims=True))
    return bank + delta * np.minimum(1., max_rms / np.maximum(rms, 1.e-12))

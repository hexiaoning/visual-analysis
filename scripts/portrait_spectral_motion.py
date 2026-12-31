"""Infer unoriented local shutter displacement from a single source image."""
import cv2
import numpy as np


def spectrum(gray):
    """Nine by nine windows, each with 12 radial and 24 angular bins."""
    if gray.shape != (448, 448) or gray.dtype != np.uint8:
        raise ValueError("Expected 448px uint8 luminance")
    window = np.outer(np.hanning(128), np.hanning(128)).astype('f')
    signal = gray.astype('f')
    high = signal-cv2.GaussianBlur(signal, (0, 0), 3.)
    angle = np.arange(24)*np.pi/24
    radius = np.geomspace(2., 52., 36)[:, None]
    sx = np.float32(64+radius*np.cos(angle))
    sy = np.float32(64+radius*np.sin(angle))
    result = []
    for y in range(0, 321, 40):
        for x in range(0, 321, 40):
            band = high[y:y+128, x:x+128]*window
            f = cv2.dft(band, flags=cv2.DFT_COMPLEX_OUTPUT)
            power = np.fft.fftshift((f*f).sum(2))
            values = cv2.remap(power, sx, sy, cv2.INTER_LINEAR)
            radial = np.log1p(values.reshape(12, 3, 24).mean(1)/1024.)
            result.append(radial-radial.mean()*.85)
    return np.stack(result)


def axis_code(flow):
    """Length and double angle; opposite temporal order has the same code."""
    x, y = np.moveaxis(flow, -1, 0)
    length = np.hypot(x, y)
    scale = np.maximum(1.e-6, length)
    return np.stack([(x*x-y*y)/scale, 2*x*y/scale, length], -1)


def rotate_code(code, bins):
    a = np.asarray(bins)*np.pi/12.
    c, s = np.cos(a), np.sin(a)
    x, y, r = np.moveaxis(code, -1, 0)
    return np.stack([x*c-y*s, y*c+x*s, r], -1).astype('f')


def infer_grid(gray, weights):
    from portrait_patch_motion import forward
    features = spectrum(gray)
    estimates = []
    for j in range(0, 24, 3):
        data = np.roll(features, j, axis=2).reshape(81, -1)
        values = forward(data, weights)[2]
        estimates.append(rotate_code(values, -j))
    return np.mean(estimates, axis=0).reshape(9, 9, 3)*20.


def aligned_path(grid, affine, guide):
    """Transform native orientation to aligned coordinates and resolve sign."""
    a = np.asarray(affine, np.float32)
    if (grid.shape != (9, 9, 3) or a.shape != (2, 3)
            or guide.shape != (512, 512, 2) or abs(np.linalg.det(a[:, :2])) < 1.e-6
            or not all(np.isfinite(x).all() for x in (a, grid, guide))):
        raise ValueError("Invalid spectral grid, affine or sign guide")
    m = a.copy()
    m[:, 2] += a[:, :2] @ np.array([63.5, 63.5])
    m[:, :2] *= 40.
    field = cv2.warpAffine(grid, m, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    u, v, length = cv2.split(field)
    theta = .5*np.arctan2(v, u)
    magnitude = np.minimum(np.maximum(length, 0.), np.hypot(u, v))
    direction = np.stack([np.cos(theta), np.sin(theta)], 2) @ a[:, :2].T
    guide = cv2.GaussianBlur(guide.astype('f'), (0, 0), 15.)
    dot = (direction*guide).sum(2)
    signed = magnitude*np.tanh(dot/.8)
    offset = cv2.GaussianBlur(direction*signed[..., None], (0, 0), 7.)
    scale = np.maximum(1., np.linalg.norm(offset, axis=2, keepdims=True)/64.)
    return np.stack([t*offset/scale for t in (.5, 1./6., -1./6., -.5)])

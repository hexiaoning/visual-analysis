"""Evaluate continuous luminance changes without a training framework."""
import numpy as np


def average_coefficients(a, b):
    """Average P1 through P4 on [a,b], including the zero-length limit."""
    if not (-1. <= a <= b <= 1.):
        raise ValueError("Expected a subinterval of [-1,1]")
    m, h = (a+b)*.5, (b-a)*.5
    second = m*m+h*h/3.
    third = m*(m*m+h*h)
    fourth = m**4+2*m*m*h*h+h**4/5.
    return (m, (3*second-1)*.5, (5*third-3*m)*.5, (35*fourth-30*second+3)/8.)


def render_shutter(image, coefficients, n=7):
    """Return n equal exposures with exact byte replay and n instantaneous views."""
    if (image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] != 3
            or coefficients.shape != (4, *image.shape[:2])
            or not np.isfinite(coefficients).all() or type(n) is not int or not 2 <= n <= 32):
        raise ValueError("Expected a BGR8 crop, four coefficient maps, 2 to 32 samples")
    times = np.linspace(-1., 1., n+1)
    windows = [average_coefficients(a, b) for a, b in zip(times, times[1:])]
    points = [average_coefficients(t, t) for t in np.linspace(-1., 1., n)]
    offsets = np.asarray(windows+points)@coefficients.reshape(4, -1)
    lows = -image.min(2).astype(int).ravel()
    highs = 255-image.max(2).astype(int).ravel()
    shutter = offsets[:n]
    # A shared multiplier keeps each pixel's curve within the color gamut.
    scale = np.minimum(1., np.minimum(
        -lows/np.maximum(1.e-12, -shutter.min(0)),
        highs/np.maximum(1.e-12, shutter.max(0))))
    bounded = np.clip(shutter*scale, lows, highs)
    integral = np.floor(bounded).astype(int)
    missing = -integral.sum(0)
    # Largest remainders minimize rounding error for each bounded sequence.
    rank = np.argsort(np.argsort(integral-bounded, axis=0), axis=0)
    integral += rank < missing
    if np.any(integral.sum(0)) or (integral < lows).any() or (integral > highs).any():
        raise ArithmeticError("Quantization failed to conserve pixel values")
    values = np.concatenate((integral, np.rint(offsets[n:]).clip(lows, highs).astype(int)))
    return (image+values.reshape(2, n, *image.shape[:2], 1)).astype('uint8')


def render_biased_shutter(image, coefficients, n=7):
    """Render P0..P3 or P0..P4. Return views and the signed sensor correction for replay."""
    if (image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] != 3
            or coefficients.ndim != 3 or coefficients.shape[0] not in (4, 5)
            or coefficients.shape[1:] != image.shape[:2]
            or not np.isfinite(coefficients).all()):
        raise ValueError("Expected a BGR8 crop and four or five finite coefficient maps")
    # Clip the shared shift before adding it, retaining chroma even near saturation.
    shift = np.rint(coefficients[0]).clip(-image.min(2).astype(int),
                                          255-image.max(2)).astype(np.int16)
    corrected = (image+shift[..., None]).astype(np.uint8)
    motion = np.zeros_like(coefficients[:4])
    motion[:len(coefficients)-1] = coefficients[1:]
    return (*render_shutter(corrected, motion, n), shift)

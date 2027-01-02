"""Blind two-pulse exposure probe. Endpoints are unordered and share a prior."""
import cv2
import numpy as np


def displacement(image):
    """Find an echo in the partly whitened band autocorrelation, in pixels between pulses."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
    band = cv2.GaussianBlur(gray, (0, 0), 2) - cv2.GaussianBlur(gray, (0, 0), 4)
    if band.std() < .01:
        return (0, 0), 0.
    amplitude = np.abs(np.fft.rfft2(band * window))
    corr = np.fft.irfft2(amplitude ** 1.4, s=gray.shape, axes=(0, 1))
    y, x = np.mgrid[-48:49, 0:49]
    radius = np.hypot(x, y)
    valid = (radius >= 12) & (radius <= 64) & ((x > 0) | (y > 0))
    peaks = corr[y, x] / max(1e-6, corr[0, 0])
    idx = np.unravel_index(np.where(valid, peaks, -np.inf).argmax(), x.shape)
    score = float(peaks[idx])
    return (int(x[idx]), int(y[idx])), score


def split(image):
    """Estimate sum and difference with independent frequency-dependent powers."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError('Expected a 512x512 BGR crop')
    (dx, dy), score = displacement(image)
    if score < .12:
        return None
    p = 96
    data = np.pad(image.astype('f'), ((p, p), (p, p), (0, 0)), mode='reflect')
    size = data.shape[0]
    u = np.fft.rfftfreq(size).astype('f')[None, :]
    v = np.fft.fftfreq(size).astype('f')[:, None]
    phase = np.pi * (dx*u + dy*v)
    c, s = np.cos(phase), np.sin(phase)
    freq = u*u + v*v
    ratio = .012 + .32 * freq / (.008 + freq)
    denom = c*c + ratio*s*s + .32*freq
    spectrum = np.fft.rfft2(data, axes=(0, 1))

    def decode(weight):
        z = np.fft.irfft2(spectrum * (weight / denom)[..., None], axes=(0, 1))
        return z[p:-p, p:-p]

    mean, delta = decode(c), decode(1j*s*ratio)
    out = np.stack([mean + delta, mean - delta, mean])
    return np.clip(np.rint(out), 0, 255).astype('uint8'), (dx, dy), score
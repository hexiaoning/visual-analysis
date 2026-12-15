"""Single-image contour and colour inference for stationary blur."""

from dataclasses import dataclass

import numpy as np
import cv2
from scipy.fft import rfft2, irfft2

if __package__:
    from .portrait_stationary_pair import detail
else:
    from portrait_stationary_pair import detail


@dataclass(frozen=True)
class Reconstruction:
    pixels: np.ndarray
    rms: float
    peak: float
    detail_gain: float
    sigma: float | None
    steps: int


def convolve(x, k):
    return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT_101)


def adjoint(x, k):
    """Fold reflected border contributions back into the original field."""
    r = k.shape[0] // 2
    if not r:
        return x * k[0, 0]
    z = cv2.copyMakeBorder(x, r, r, r, r, cv2.BORDER_CONSTANT)
    z = cv2.filter2D(z, -1, k[::-1, ::-1], borderType=cv2.BORDER_CONSTANT)
    z[r + 1 : 2 * r + 1] += z[r - 1 :: -1]
    z[-2 * r - 1 : -r - 1] += z[: -r - 1 : -1]
    z[:, r + 1 : 2 * r + 1] += z[:, r - 1 :: -1]
    z[:, -2 * r - 1 : -r - 1] += z[:, : -r - 1 : -1]
    return z[r:-r, r:-r]


def pcg(x, rhs, apply, pre, steps):
    error = rhs - apply(x)
    d = pre(error)
    mass = np.sum(error * d, dtype=np.float64)
    for _ in range(steps):
        if mass <= 1.0e-10:
            break
        delta = apply(d)
        denom = np.sum(delta * d, dtype=np.float64)
        if not np.isfinite(denom) or denom <= 0:
            raise ArithmeticError("nonpositive normal operator")
        length = np.float32(mass / denom)
        x = x + length * d
        error -= length * delta
        z = pre(error)
        update = np.sum(error * z, dtype=np.float64)
        d = z + np.float32(update / mass) * d
        mass = update
    return x


def preconditioner(shape, k, beta, ridge):
    h, w = shape
    g = np.zeros(shape, np.float32)
    g[: len(k), : len(k)] = k
    f = np.sin(np.pi * np.fft.fftfreq(h))[:, None] ** 2 + np.sin(np.pi * np.fft.rfftfreq(w)) ** 2
    inv = np.float32(1.0 / (abs(rfft2(g)) ** 2 + 4 * beta * f + ridge))
    return lambda y: irfft2(rfft2(y, axes=(0, 1)) * inv[..., None], s=shape, axes=(0, 1))


def weight(reference, axis, lum, colour, floor):
    # Local precision of the colour differences for each gradient orientation.
    d = np.diff(reference, axis=axis)
    luminance = d.mean(axis=2, keepdims=True)
    energy = cv2.GaussianBlur(luminance * luminance, (5, 5), 0.94)[..., None]
    smooth = (floor**2 + 0.5 * luminance * luminance + 0.5 * energy) ** (-0.68)
    cross = cv2.GaussianBlur((d - luminance) * luminance, (7, 7), 1.45)
    gain = cross / (cv2.GaussianBlur(luminance * luminance, (7, 7), 1.45)[..., None] + 45.0)
    chroma = np.mean((d - luminance * (1.0 + gain)) ** 2, axis=2)
    scale = (1 + cv2.GaussianBlur(chroma, (5, 5), 1.0)[..., None] / 12.0) ** (-0.64)
    return lum * smooth * (floor**1.36), colour * scale, gain


def regularizer(x, weights):
    total = np.zeros_like(x)
    for axis, (luma, chroma, gain) in enumerate(weights):
        d = np.diff(x, axis=axis)
        luminance = d.mean(axis=2, keepdims=True)
        v = chroma * (d - luminance * (1.0 + gain))
        term = luma * luminance + v - np.mean(v * (1.0 + gain), axis=2, keepdims=True)
        z = total.swapaxes(0, axis)
        z[1:] += term.swapaxes(0, axis)
        z[:-1] -= term.swapaxes(0, axis)
    return total


def recover(raw, kernel, lum=0.002, colour=0.018, floor=4.0, loops=4, steps=42):
    """Iteratively estimate cross-channel gradient coupling, in 8-bit units."""
    k = np.asarray(kernel, dtype=np.float32)
    if (
        raw.ndim != 3
        or raw.shape[2] != 3
        or raw.dtype != np.uint8
        or min(raw.shape[:2]) < 8
        or k.ndim != 2
        or k.shape[0] != k.shape[1]
        or len(k) % 2 == 0
        or len(k) > min(raw.shape[:2])
        or not np.isfinite(k).all()
        or k.min() < 0
        or not np.isclose(k.sum(), 1.0)
        or not np.isfinite([lum, colour, floor]).all()
        or min(lum, colour, floor) <= 0
        or min(steps, loops) < 1
    ):
        raise ValueError(
            "Expected RGB8, square odd nonnegative unit kernel and positive parameters"
        )
    y = np.float32(raw)
    rhs = adjoint(y, k)
    x = y
    ridge = 0.000045
    pre = preconditioner(y.shape[:2], k, 0.0019, ridge)
    for stage in range(loops):
        weights = [weight(x, a, lum, colour, floor) for a in (0, 1)]

        def normal(t):
            return adjoint(convolve(t, k), k) + regularizer(t, weights) + ridge * t

        x = np.clip(pcg(x, rhs + ridge * x, normal, pre, steps), 0, 255)
    return x


def _gaussian(sigma):
    axis = np.arange(-4, 5, dtype=np.float32)
    d2 = axis[:, None] ** 2 + axis**2
    g = np.exp(-0.5 * d2 / np.float32(sigma * sigma))
    active = np.flatnonzero(g.max(0) > 1.0e-5)
    sl = slice(active[0], active[-1] + 1)
    g = np.ascontiguousarray(g[sl, sl])
    return g / g.sum()


def shutter(k):
    """Quantize a stationary shutter for independent positive RGB8 replay."""
    if len(k) > 19:
        raise ValueError("Shutter exceeds the verification window")
    mass = np.pad(np.float64(k), (19 - len(k)) // 2)
    weights = (2**20) * mass.ravel() / mass.sum()
    counts = np.floor(weights).astype(np.int64)
    order = np.argsort(counts - weights, kind="stable")
    counts[order[: 2**20 - int(counts.sum())]] += 1
    return counts.reshape(19, 19)


def _attempt(raw, kernel, baseline, sigma):
    return replay_candidate(raw, kernel, recover(raw, kernel), baseline, sigma)


def replay_candidate(raw, kernel, x, baseline, sigma=None):
    """Validate the final rounded candidate, returning None on failed replay."""
    if (x.shape != raw.shape or not np.isfinite(x).all() or not np.isfinite(baseline)
            or baseline <= 0):
        raise ValueError("Invalid replay parameters")
    x = np.clip(x, 0, 255)
    k = np.float32(kernel)
    optical = shutter(k) / float(2**20)
    if np.all(raw == raw[:, :, :1]):
        x = np.repeat(x.mean(2, keepdims=True), 3, axis=2)
    for step in range(81):
        if step % 4 == 0:
            image = np.uint8(np.rint(x))
            residual = (convolve(image.astype(np.float64), optical) - raw) / 255.0
            rms = float(np.sqrt(np.mean(residual**2)))
            peak = float(np.max(np.abs(residual)))
            if rms <= 0.0055 and peak <= 0.018:
                gain = detail(image) / baseline
                if gain < 1.10 or (sigma is not None and gain > 1.8):
                    return None
                return Reconstruction(image, rms, peak, gain, sigma, step)
        if step < 80:
            x = np.clip(x + adjoint(raw - convolve(x, k), k), 0, 255)
    return None


def reconstruct(raw, estimated):
    """Test the single-frame PSF first. If it fails, try bounded mild blur.

    A single contour hypothesis is returned. Its replay quality is not the
    probability that any hidden facial detail is correct.
    """
    if raw.shape != (96, 96, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected a 96x96 RGB8 face crop")
    baseline = max(detail(raw), 1.0e-4)
    if estimated is not None:
        trial = _attempt(raw, estimated, baseline, None)
        if trial is not None:
            return trial
    for sigma in (0.69, 0.60, 0.53, 0.47):
        trial = _attempt(raw, _gaussian(sigma), baseline, sigma)
        if trial is not None:
            return trial
    return None

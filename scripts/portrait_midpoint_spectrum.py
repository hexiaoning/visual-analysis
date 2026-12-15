"""Local Fourier estimates of two sharp sources sharing a blurred midpoint."""

import numpy as np


def midpoint_offset(half_change, ridge):
    """Return the filter for the second endpoint minus the observed midpoint.

    In one band let M = (1 + H) X, with endpoints X and (1 + 2H) X.
    Estimate X by ridge inversion and use H X as the signed offset. Keeping
    the original M in both reconstructions avoids attenuating the midpoint.
    """
    h = np.asarray(half_change, dtype=np.complex128)
    if (not h.size or not np.isfinite(h).all() or not np.isscalar(ridge)
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected finite band changes and positive regularization")
    response = 1. + h
    return h * response.conj() / (np.abs(response)**2 + ridge)


def _translation(step, frequency):
    """Fourier multiplier of a bilinear sample at x + step."""
    whole = np.floor(step)
    part = step - whole
    return np.exp(1j * whole * frequency) * (1. + part * np.expm1(1j * frequency))


def local_pair_offset(center, kernel, motion, *, amount, detail, ridge, tile=48):
    """Estimate a signed pair offset from a blur-only inverse and fitted PSF.

    Motion is an H x W x 2 displacement field in (x, y) pixels. The camera
    kernel is a stationary approximation used only to propose changes.
    Endpoints require a separate replay check with the full fitted camera.
    """
    center = np.asarray(center, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    motion = np.asarray(motion, dtype=np.float64)
    if (center.ndim != 3 or min(center.shape) < 1 or motion.shape != center.shape[:2] + (2,)
            or not np.isfinite(center).all() or not np.isfinite(motion).all()
            or not isinstance(tile, int) or tile < 4 or tile % 2
            or kernel.ndim != 2 or any(n % 2 == 0 or n > tile for n in kernel.shape)
            or not np.isfinite(kernel).all() or np.any(kernel < 0.)
            or not np.isclose(kernel.sum(), 1.)
            or not np.isfinite([amount, detail, ridge]).all() or amount < 0 or ridge <= 0):
        raise ValueError("Expected valid image, flow, odd normalized kernel and filter parameters")
    step = tile // 2
    height, width = center.shape[:2]
    padded = np.pad(center, ((step, tile), (step, tile), (0, 0)), mode="reflect")
    offsets = np.zeros_like(padded)
    weights = np.zeros(padded.shape[:2])
    # Each tile is analyzed and synthesized with the same window.
    axis = np.sin(np.pi * (np.arange(tile) + .5) / tile)
    window = np.outer(axis, axis)
    taper = window[:, :, None]
    fy = (2. * np.pi * np.fft.fftfreq(tile))[:, None]
    fx = 2. * np.pi * np.fft.rfftfreq(tile)
    power = np.abs(np.fft.rfft2(kernel, s=(tile, tile), axes=(0, 1)))**2
    penalty = .010 + .0007 * (4. - 2. * np.cos(fx) - 2. * np.cos(fy))
    hidden = penalty / (power + penalty)
    sharpen = detail * (1. - np.exp(-.5 * 1.1**2 * (fx**2 + fy**2)))
    for y in range(0, height + step, step):
        for x in range(0, width + step, step):
            dx, dy = motion[min(y, height - 1), min(x, width - 1)]
            warp = _translation(dx, fx) * _translation(dy, fy)
            h = .5 * amount * hidden * (warp - 1. + sharpen)
            transfer = midpoint_offset(h, ridge)
            area = np.s_[y:y+tile, x:x+tile]
            block = padded[area]
            # Removing local DC prevents texture changes in constant regions.
            mean = block.mean(axis=(0, 1))
            spectrum = np.fft.rfft2((block - mean) * taper, axes=(0, 1))
            filtered = np.fft.irfft2(spectrum * transfer[:, :, None], axes=(0, 1))
            offsets[area] += filtered * taper
            weights[area] += window**2
    crop = np.s_[step:step+height, step:step+width]
    return (offsets[crop] / weights[crop][:, :, None]).astype(np.float32)

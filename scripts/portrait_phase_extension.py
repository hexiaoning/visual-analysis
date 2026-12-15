"""Single-frame local phase alignment for weakly observed portrait detail."""
import cv2
import numpy as np
from scipy.fft import rfft2, irfft2


if __package__:
    from . import portrait_stationary_pair as pair
else:
    import portrait_stationary_pair as pair


def _projector(shape, kernel, ridge):
    h, w = shape
    kh, kw = kernel.shape
    if (kh % 2 != 1 or kw % 2 != 1 or kh > 2*h-2 or kw > 2*w-2
            or not np.isfinite(kernel).all() or kernel.min() < 0
            or not np.allclose(kernel, kernel[::-1, ::-1], rtol=0., atol=1.e-6)
            or abs(float(kernel.sum()) - 1.) > 1.e-4 or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected a normalized nonnegative optical kernel and positive ridge")
    plane = np.zeros((2*h-2, 2*w-2), np.float32)
    plane[:kh, :kw] = kernel
    transfer = rfft2(np.roll(plane, (-(kh//2), -(kw//2)), axis=(0, 1)))
    mask = (ridge / (np.abs(transfer)**2 + ridge)).astype(np.float32)

    def apply(x):
        reflected = np.pad(x, ((0, h-2), (0, w-2)), mode="reflect")
        return irfft2(rfft2(reflected) * mask, s=plane.shape)[:h, :w]

    return apply


def _smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def _offset(x, grid, dx, dy):
    return cv2.remap(x, grid[0]+dx, grid[1]+dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def phase_step(center, kernel, *, ridge=.008):
    """Return a signed luma proposal, before a full quantized replay check.

    Compare high-frequency energy to the continuation of edges from coarser
    scales. Estimate local offsets by soft voting over a 5x5 displacement grid.
    Reproject the correction after interpolation because spatially varying
    displacement can leak into the passband. A vote is not a probability.
    """
    if (center.ndim != 3 or center.shape[2] != 3 or min(center.shape[:2]) < 8
            or center.dtype.kind != "f" or not np.isfinite(center).all()
            or center.min() < 0 or center.max() > 1 or kernel.ndim != 2):
        raise ValueError("Expected a normalized floating-point image and 2D kernel")
    image = center.astype(np.float32).mean(axis=2)
    project = _projector(image.shape, kernel, ridge)
    observed = project(image - image.mean())
    visible = image - observed
    smooth = _smooth(visible, 1.1)
    difference = visible - smooth
    # A saturating edge profile predicts higher harmonics from visible bands.
    scale = np.sqrt(_smooth(difference**2, 1.5) + .007**2)
    guide = project(difference + scale * np.tanh(2.5*difference/scale))
    power = _smooth(guide**2, 3.5) + .002**2
    rows, cols = np.indices(image.shape, dtype=np.float32)
    maps = cols, rows
    energy = _smooth(observed**2, 3.5)
    response = []
    offsets = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            shifted = _offset(observed, maps, dx, dy)
            cover = _offset(energy, maps, dx, dy)
            corr = _smooth(guide*shifted, 3.5) / np.sqrt(power*(cover + .002**2))
            response.append(corr - .032*(dx*dx+dy*dy))
            offsets.append((dx, dy))
    logits = np.stack(response)
    weights = np.exp(14.*(logits-logits.max(axis=0)))
    weights /= weights.sum(axis=0)
    spatial = np.array(offsets, dtype=np.float32)
    dx, dy = (np.sum(weights * v[:, None, None], axis=0) for v in spatial.T)
    # The projection suppresses changes in resolved bands. This is approximate
    # for oblique motion, so replay must use the original spatial operator.
    moved = _offset(image, maps, 2.*dx, 2.*dy)
    # Boost the high-frequency continuation near coherent transitions.
    continuation = project(image - _smooth(image, 1.1))
    correction = project(moved - image) + .42*continuation
    return np.repeat(correction[..., None], 3, axis=2)


def extension(raw, center, kernel, replay, compare, gate):
    """Return a replayable trial and its bidirectional separation from center.

    Keep the center. Append the trial only when the last return value is true.
    The callback provides keyed distances on the same scales and facial regions.
    """
    if (raw.shape != center.shape or raw.dtype != np.uint8 or center.dtype != np.uint8
            or not np.isfinite(gate) or gate <= 0):
        raise ValueError("Expected matching byte images and a positive threshold")
    anchor = center.astype(np.float32)/255.
    change = phase_step(anchor, kernel)
    floor = max(pair.detail(raw), pair.detail(center))
    for scale in (1., .75, .5, .25):
        candidate = pair.probe(raw, anchor, change, scale, replay)
        if candidate is None or candidate.detail <= floor:
            continue
        forward = compare(center, candidate.pixels)
        backward = compare(candidate.pixels, center)
        required = {f"{side}:{part}" for side in (128, 256, 512)
                    for part in ("eye-left", "eye-right", "nose", "mouth")}
        if not all(required <= values.keys() and all(
                np.isfinite(values[k]) and values[k] >= 0 for k in required)
                for values in (forward, backward)):
            return candidate, {}, False
        gaps = {key: min(forward[key], backward[key]) for key in sorted(required)}
        return candidate, gaps, max(gaps.values()) > gate
    return None, {}, False

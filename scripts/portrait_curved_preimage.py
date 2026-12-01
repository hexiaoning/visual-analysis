"""Shape smooth replay corrections with curvature and visible face edges."""

from numbers import Integral

import cv2
import numpy as np

from portrait_weighted_preimage import _integer_rows, _project_rows, _rows


LAPLACIAN = np.array([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]], np.float32)
LUMA = np.array([.114, .587, .299], np.float32)


def _interval_rows(values, lower, upper):
    """Euclidean projection of each float row onto bounded pixels and sums."""
    clipped = np.clip(values, 0., 255.)
    sums = clipped.sum(axis=1, dtype=np.float64)
    targets = np.clip(sums, lower, upper)
    needs_shift = sums != targets
    if needs_shift.any():
        clipped[needs_shift] = _project_rows(values[needs_shift], targets[needs_shift])
    return clipped


def _edge_coefficients(source, region, smoothness, edge_strength):
    gray = cv2.GaussianBlur(source @ LUMA, (0, 0), .65)
    x = .5*(region[:, 1:] + region[:, :-1])
    y = .5*(region[1:] + region[:-1])
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    return ((smoothness + edge_strength*x*dx/(4.+dx))[..., None],
            (smoothness + edge_strength*y*dy/(4.+dy))[..., None])


def _laplace(value):
    return cv2.filter2D(value, -1, LAPLACIAN, borderType=cv2.BORDER_REPLICATE)


def _energy(delta, target, weight, chroma, wx, wy, curvature):
    deviation = delta-target
    hue = deviation - deviation.mean(axis=2, keepdims=True)
    dx, dy = np.diff(delta, axis=1), np.diff(delta, axis=0)
    return float((weight*deviation**2).sum(dtype=np.float64) + (chroma*hue**2).sum(dtype=np.float64)
                 + (wx*dx**2).sum(dtype=np.float64) + (wy*dy**2).sum(dtype=np.float64)
                 + curvature*np.square(_laplace(delta)).sum(dtype=np.float64))


def project_curved_preimage(camera, observation, draft, anchor, attention, *, weight=3., chroma=6.,
                            smoothness=18., curvature=8., edge_strength=24., iterations=28,
                            anchor_radius=0., fixed_sums=False, opencl=False):
    """Reduce spatial roughness while staying within the original camera bins.

    Differences and curvature apply to the correction, preserving existing
    texture in the draft. Larger draft gradients inside attention receive
    stronger protection. Retain the exact anchor if optimization and integer
    rounding fail to improve this objective. A positive anchor radius keeps a
    low-pass estimate of the anchor's tone as the penalty's reference.
    """
    obs, original, seed = map(np.asarray, (observation, draft, anchor))
    focus = np.asarray(attention, dtype=np.float32)
    side = camera.scale
    knobs = (weight, chroma, smoothness, curvature, edge_strength)
    if (obs.ndim != 3 or not obs.size or obs.shape[-1] != 3 or obs.dtype != np.uint8
            or original.dtype != np.uint8 or seed.dtype != np.uint8 or seed.shape != original.shape
            or original.shape != (obs.shape[0]*side, obs.shape[1]*side, 3)
            or focus.shape != original.shape[:2] or not np.isfinite(focus).all()
            or np.any((focus < 0.) | (focus > 1.)) or not all(np.isfinite(n) and 0. <= n <= 300. for n in knobs)
            or not np.isfinite(anchor_radius) or not 0. <= anchor_radius <= 32.
            or isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Integral) or iterations < 1):
        raise ValueError("Expected valid camera images, a unit attention field and bounded penalties")
    if not camera.contains(obs, seed):
        raise ValueError("Anchor must reproduce the observation")
    if opencl and not cv2.ocl.useOpenCL():
        raise RuntimeError("OpenCL curvature filtering is unavailable")

    if fixed_sums:
        lower = upper = camera.blocks(seed).sum(axis=1, dtype=np.int64)
    else:
        lower, upper = [limits.ravel() for limits in camera.bounds(obs)]
    starting_sums = camera.blocks(original).sum(axis=1, dtype=np.int64)
    if np.all((starting_sums >= lower) & (starting_sums <= upper)):
        return original.copy()

    source = original.astype(np.float32)
    current = ahead = seed.astype(np.float32)
    tone = cv2.GaussianBlur(current-source, (0, 0), anchor_radius) if anchor_radius else 0.
    local = 1. + weight*focus[..., None]
    color = chroma*focus[..., None]
    wx, wy = _edge_coefficients(source, focus, smoothness, edge_strength)
    step = np.float32(1. / (1. + weight + chroma + 8.*(smoothness + edge_strength) + 64.*curvature))
    for iteration in range(iterations):
        delta = ahead - source
        deviation = delta-tone
        gradient = local*deviation + color*(deviation-deviation.mean(axis=2, keepdims=True))
        dx, dy = np.diff(delta, axis=1)*wx, np.diff(delta, axis=0)*wy
        gradient[:, 1:] += dx
        gradient[:, :-1] -= dx
        gradient[1:] += dy
        gradient[:-1] -= dy
        if curvature:
            laplace = _laplace(_laplace(cv2.UMat(delta) if opencl else delta))
            gradient += curvature*(laplace.get() if opencl else laplace)
        result = _interval_rows(_rows(ahead-step*gradient, side), lower, upper)
        next_image = result.reshape(*obs.shape, side, side).transpose(0, 3, 1, 4, 2).reshape(source.shape)
        ahead = next_image + (iteration/(iteration+3.))*(next_image-current)
        current = next_image

    fraction = np.clip(_rows(current, side), 0., 255.)
    sums = np.clip(np.rint(fraction.sum(axis=1, dtype=np.float64)).astype(np.int64), lower, upper)
    result = camera.image(_integer_rows(fraction, sums), obs.shape)
    if not np.array_equal(camera.blocks(result).sum(axis=1, dtype=np.int64), sums):
        grid = sums.reshape(obs.shape)
        result = camera.project_sum_intervals(result, grid, grid)

    if (_energy(result.astype(np.float32)-source, tone, local, color, wx, wy, curvature)
            < _energy(seed.astype(np.float32)-source, tone, local, color, wx, wy, curvature)):
        return result
    return seed.copy()

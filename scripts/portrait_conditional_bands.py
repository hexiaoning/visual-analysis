"""Fit conditional detail filters from sharp pairs with a known stationary training camera."""
import cv2
import numpy as np
from scipy.fft import rfft2, irfft2


def bands(raw, base, anchor, kernel):
    """Return luminance and color regressors, modulated by local texture energy."""
    if (raw.shape != base.shape or base.shape != anchor.shape or anchor.ndim != 3
            or anchor.shape[2] != 3 or min(anchor.shape[:2]) < 8
            or not all(np.isfinite(x).all() for x in (raw, base, anchor, kernel))
            or kernel.ndim != 2 or not all(n % 2 for n in kernel.shape)
            or np.min(kernel) < 0. or abs(kernel.sum() - 1.) > 1.e-4):
        raise ValueError('Invalid stationary camera or image grid')
    h, w = raw.shape[:2]
    shape = (2*h-2, 2*w-2)
    impulse = np.zeros(shape, np.float32)
    ky, kx = kernel.shape
    if ky > shape[0] or kx > shape[1] or not np.allclose(kernel, kernel[::-1, ::-1], atol=1.e-6):
        raise ValueError('Expected a centered, symmetric aperture')
    impulse[:ky, :kx] = kernel
    response = rfft2(np.roll(impulse, (-(ky//2), -(kx//2)), (0, 1))).real[..., None]
    power = response**2

    def spectrum(image):
        return rfft2(np.pad(image, ((0, h-2), (0, w-2), (0, 0)), mode='reflect'), axes=(0, 1))

    def image(f):
        return irfft2(f, s=shape, axes=(0, 1))[:h, :w]

    def high(x):
        return x - cv2.GaussianBlur(x, (0, 0), 1.)

    residual = spectrum(raw) - response*spectrum(anchor)
    adjustment = spectrum(anchor - base)
    detail = high(anchor)
    texture = cv2.GaussianBlur(np.mean(detail**2, axis=2), (0, 0), 1.5)
    weight = (texture / (.016**2 + texture))[..., None, None]
    inputs = [detail, high(detail), anchor-base, high(anchor-base)]
    for ridge in (.0001, .001, .01, .1):
        inputs.append(image(residual*(response/(power+ridge))))
        inputs.append(image(adjustment*(ridge/(power+ridge))))
    values = np.stack(inputs, axis=-1)
    # Even when camera direction breaks axial reflection, only the central
    # patch is used for fitting. Evaluation replays the actual spatial PSF.
    light = values.mean(axis=2, keepdims=True)
    color = values - light
    def modulate(x):
        return np.concatenate((x*(1.-weight), x*weight), axis=-1)
    return modulate(light), modulate(color)


def sample(features, anchor, targets, border=8):
    """Accumulate two normal equations without keeping training patches."""
    if (not isinstance(border, int) or border < 1 or 2*border >= min(anchor.shape[:2])
            or len(targets) != 2 or any(x.shape != anchor.shape for x in targets)
            or len(features) != 2 or not np.isfinite(anchor).all()
            or not all(np.isfinite(x).all() for x in targets)):
        raise ValueError('Invalid paired training patch or border')
    delta = np.stack(targets, axis=-1) - anchor[..., None]
    y = delta.mean(axis=2, keepdims=True)
    result = []
    for design, error in zip(features, (y, delta-y), strict=True):
        rows = np.concatenate((design, error), axis=-1)
        rows = rows[border:-border, border:-border].reshape(-1, rows.shape[-1])
        result.append((rows.T @ rows).astype(np.float64))
    return np.stack(result)


def fit(moment, outputs=2, penalty=.002):
    if (moment.ndim != 3 or moment.shape[0] != 2 or moment.shape[1] != moment.shape[2]
            or not 0 < outputs < moment.shape[-1] or not np.isfinite(moment).all()
            or not np.isfinite(penalty) or penalty <= 0.):
        raise ValueError("Expected two finite moment matrices and positive regularization")
    systems = []
    for gram in moment:
        lhs = gram[:-outputs, :-outputs]
        scale = np.maximum(np.diag(lhs), max(1.e-12, np.mean(np.diag(lhs))*.01))
        systems.append(np.linalg.solve(lhs+penalty*np.diag(scale), gram[:-outputs, -outputs:]))
    return np.asarray(systems, np.float32)


def estimate(features, anchor, weights):
    light, color = features
    if (weights.shape != (2, light.shape[-1], 2) or not np.isfinite(weights).all()
            or light.shape[:3] != (*anchor.shape[:2], 1) or color.shape[:3] != anchor.shape):
        raise ValueError('Paired filter shape mismatch')
    return anchor[..., None] + (light @ weights[0]) + (color @ weights[1])


def disk_proposal(observation, base, anchor, kernel, weights, sparse_step):
    """Predict a common center, then take half a sparse-gradient correction.

    The caller must check the clipped pixels against the same capture model.
    A failed optical replay falls back to the original candidate set.
    """
    pair = estimate(bands(observation, base, anchor, kernel), anchor, weights)
    center = .5 * (pair[..., 0] + pair[..., 1])
    change = sparse_step(center)
    if change.shape != center.shape or not np.isfinite(change).all():
        raise ValueError('Expected a finite registered sparse correction')
    return center + .5 * change

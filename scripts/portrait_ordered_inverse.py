"""Estimate two conditional portrait appearances from one blur and a fitted PSF.

All training statistics are accumulated from other portraits. The predictions
are proposal targets only. The actual decoded pixels still need camera replay.
"""
import cv2
import numpy as np


def _bands(image, psf):
    """Separate inverse-filter responses by camera power and spatial frequency."""
    raw = np.asarray(image, dtype=np.float64)
    k = np.asarray(psf, dtype=np.float64)
    if (raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 2
            or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 255
            or k.ndim != 2 or any(n % 2 == 0 for n in k.shape)
            or not np.isfinite(k).all() or k.min() < 0 or k.sum() <= 0):
        raise ValueError("Expected a finite RGB image in code values and an odd nonnegative PSF")
    pad = max(16, max(k.shape) // 2)
    x = np.pad(raw, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = x.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)
    lap = 4. - 2. * np.cos(2. * np.pi * fy) - 2. * np.cos(2. * np.pi * fx)
    kernel = np.zeros((h, w))
    kernel[:k.shape[0], :k.shape[1]] = k / k.sum()
    kernel = np.roll(kernel, (-(k.shape[0] // 2), -(k.shape[1] // 2)), axis=(0, 1))
    transfer = np.fft.rfft2(kernel)
    power = np.abs(transfer)**2
    obs = np.fft.rfft2(x, axes=(0, 1))

    def response(f):
        y = np.fft.irfft2(obs * f[:, :, None], s=(h, w), axes=(0, 1))
        return y[pad:-pad, pad:-pad].astype(np.float32)

    # Keep DC exact even for a wide blur. Adjacent differences isolate the
    # low-response bands, including directional zeros of a motion camera.
    penalty = lap * (.45 + .15 * lap)
    inverse = [transfer.conj() / (power + r * penalty)
               for r in (.020, .003, .00040, .00005)]
    center = response(inverse[1])
    bands = [response(inverse[0] - 1.)]
    for lower, upper in zip(inverse, inverse[1:]):
        diff = upper - lower
        bands.extend((response(diff), response(diff * (lap / 4. - 1.))))
    bands.extend(response(inverse[1] * (1. - np.exp(-r * lap))) for r in (.18, .9))
    return center, bands


def _energy(band):
    gray = band.mean(axis=2)
    return np.sqrt(cv2.GaussianBlur(gray * gray, (0, 0), 2.) + .01)


def features(image, psf):
    center, bands = _bands(image, psf)
    strength = _energy(bands[-1])
    tail = _energy(bands[5])
    mid = _energy(bands[3])
    # Local band ratios vary with texture and the credibility of the inverse.
    gates = (np.ones_like(strength), strength / (strength + 7.),
             mid / (mid + 2.), tail / (tail + mid + .5),
             tail / (tail + 2.), mid / (strength + mid + .5))
    basis = np.stack(bands, axis=3)
    mean = np.broadcast_to(basis.mean(axis=2, keepdims=True), basis.shape)
    paired = np.concatenate((basis, mean), axis=3)
    return center, np.concatenate([paired * gate[:, :, None, None] for gate in gates], axis=3)


class OrderedInverse:
    """Streaming ridge fit on consistent first and second source labels."""

    def __init__(self):
        self.gram = None
        self.cross = None

    def observe(self, image, psf, first, second, *, stride=1, phase=0):
        if (not isinstance(stride, int) or not isinstance(phase, int)
                or not 0 <= phase < stride):
            raise ValueError("Invalid training lattice")
        center, values = features(image, psf)
        targets = np.stack((first, second), axis=-1).astype(np.float64)
        if (targets.shape != center.shape + (2,) or not np.isfinite(targets).all()
                or targets.min() < 0 or targets.max() > 255 or stride > min(center.shape[:2])):
            raise ValueError("Invalid paired targets or sampling stride")
        take = np.s_[phase::stride, phase::stride]
        x = values[take].reshape(-1, values.shape[-1]).astype(np.float64)
        y = (targets[take] - center[take][..., None]).reshape(-1, 2)
        gram, cross = x.T @ x, x.T @ y
        if self.gram is None:
            self.gram, self.cross = gram, cross
        else:
            self.gram += gram
            self.cross += cross

    def solve(self, ridge=.0001):
        if self.gram is None or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Observe training pairs and use positive regularization")
        scale = np.maximum(np.diag(self.gram), 1.)
        return np.linalg.solve(self.gram + np.diag(ridge * scale), self.cross)


def predict(image, psf, weights):
    """Return first and second proposals as two floating-point RGB frames."""
    center, values = features(image, psf)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (values.shape[-1], 2) or not np.isfinite(weights).all():
        raise ValueError("Expected two fitted outputs per feature")
    result = center[..., None] + values @ weights
    return np.moveaxis(result.clip(0., 255.), -1, 0)

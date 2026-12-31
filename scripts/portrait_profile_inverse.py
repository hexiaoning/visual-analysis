"""Conditional line-profile inversion for a single observed exposure."""
import cv2
import numpy as np
from portrait_patch_motion import forward


def profiles(signal):
    """Normalize a batch of uniformly sampled profiles around the centre."""
    if signal.shape[-1] != 33 or signal.dtype != np.float32:
        raise ValueError("Expected 33 float32 samples along each path")
    local = signal-signal[..., 16:17]
    contrast = np.sqrt(9.+np.mean(local**2, axis=-1, keepdims=True))
    slopes = np.diff(signal, axis=-1)
    data = np.concatenate((local/contrast, slopes/contrast,
                           np.log(contrast)/5.), axis=-1)
    return data, contrast


def render(raw, motion, weights):
    """Predict four sharp samples across an exposure from one motion guess."""
    motion = np.asarray(motion, dtype='f')
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            motion.shape != (2,) or not np.isfinite(motion).all()
            or np.linalg.norm(motion) > 128):
        raise ValueError("Expected BGR8 and a finite two-dimensional displacement")
    if np.linalg.norm(motion) < 1.:
        return [raw.copy() for _ in range(4)]
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    result = np.empty((4, 512, 512, 3), 'uint8')
    for start in range(0, 512, 32):
        rows = slice(start, start+32)
        y, x = np.indices((32, 512), dtype='f')
        y += start
        data = np.stack([cv2.remap(gray, x+t*motion[0], y+t*motion[1],
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                         for t in np.arange(-16, 17, dtype='f')/8.], -1)
        a, scale = profiles(data)
        b, _ = profiles(data[..., ::-1])
        d = (forward(a, weights)[2]+forward(b, weights)[2][..., ::-1])*.5
        change = np.clip(scale*d, -100., 100.)
        pics = raw[rows].astype('f')+np.moveaxis(change, -1, 0)[..., None]
        result[:, rows] = np.clip(np.rint(pics), 0, 255)
    return list(result)


def coherent(raw, frames):
    """Retain spatially coherent luminance changes with zero exposure bias."""
    if (raw.dtype != np.uint8 or raw.shape != (512, 512, 3) or len(frames) != 4
            or any(p.dtype != raw.dtype or p.shape != raw.shape for p in frames)):
        raise ValueError("Expected an observation and four BGR8 frames")
    base = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    residuals = []
    for p in frames:
        delta = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)-base
        low = cv2.GaussianBlur(delta, (0, 0), 2.)
        spread = cv2.GaussianBlur((delta-low)**2, (0, 0), 2.)
        residuals.append(low/np.sqrt(1.+spread/225.))
    a, b, c, d = residuals
    bias = (a+2*b+2*c+d)/6.
    shifts = np.stack(residuals)-bias
    low = raw.min(2).astype('f')
    high = 255.-raw.max(2)
    scale = np.minimum(1., np.minimum(low/np.maximum(-shifts.min(0), 1.e-5),
                                      high/np.maximum(shifts.max(0), 1.e-5)))
    return [np.rint(raw+(shift*scale)[..., None]).astype('uint8') for shift in shifts]

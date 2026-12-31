"""Single-exposure motion consensus and seven-sample translation inversion."""
import cv2
import numpy as np


def consensus(grid, affine):
    """Pool axes before resolving temporal order, weighting the aligned face."""
    a = np.asarray(affine, dtype='f')
    if (grid.shape != (9, 9, 3) or a.shape != (2, 3)
            or not np.isfinite(grid).all() or not np.isfinite(a).all()
            or abs(np.linalg.det(a[:, :2])) < 1.e-6):
        raise ValueError("Expected a finite spectral grid and invertible affine")
    y, x = np.indices((9, 9), dtype='f')*40+63.5
    pos = np.stack([x, y], -1) @ a[:, :2].T+a[:, 2]
    dist = ((pos-[256., 290.])/[100., 116.])**2
    weights = np.exp(-dist.sum(2)*.5)
    u, v, r = np.moveaxis(grid, -1, 0)
    length = np.maximum(r, 0.)
    norm = np.hypot(u, v)
    w = weights*np.minimum(norm, length)
    axis = (grid[..., :2]*(w/np.maximum(norm, 1.e-6))[..., None]).sum((0, 1))
    if np.linalg.norm(axis) <= 1.e-6:
        return np.zeros(2, dtype='f')
    angle = .5*np.arctan2(axis[1], axis[0])
    direction = a[:, :2] @ [np.cos(angle), np.sin(angle)]
    span = np.sum(w*length)/w.sum()
    return (direction*min(span, 64./np.linalg.norm(direction))).astype('f')


def translate(im, offset):
    m = np.eye(2, 3, dtype='f')
    m[:, 2] = -offset
    return cv2.warpAffine(im, m, im.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)


def seven(raw, motion, penalty=.015, *, bounded=False):
    """Invert the discrete bilinear exposure, then sample times 0, 2, 4, 6."""
    motion = np.asarray(motion, dtype='f')
    if (motion.shape != (2,) or not np.isfinite(motion).all()
            or not np.isfinite(penalty) or penalty <= 0 or raw.dtype != np.uint8
            or raw.ndim != 3 or raw.shape[2] != 3 or np.linalg.norm(motion) > 128):
        raise ValueError("Invalid observation, motion or penalty")
    offsets = np.arange(-3, 4, dtype='f')[:, None]*motion/6.
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    pad = 80
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    impulse = np.zeros_like(padded)
    impulse[pad, pad] = 1.
    kernel = sum(translate(impulse, d) for d in offsets)/7.
    h = np.fft.rfft2(np.roll(kernel, (-pad, -pad), axis=(0, 1)))
    correction = (1.-h)*h.conj()/(np.abs(h)**2+penalty)
    if bounded:
        # Shrink the inverse at frequencies with little measured power or
        # destructive phase reversal. Never flip an observed edge.
        fy = np.fft.fftfreq(padded.shape[0])[:, None]
        fx = np.fft.rfftfreq(padded.shape[1])[None, :]
        limit = 1.6/(1.+64.*(fx*fx+fy*fy))
        correction = np.clip(correction.real, 0., limit)
    change = np.fft.irfft2(np.fft.rfft2(padded)*correction, s=padded.shape,
                           axes=(0, 1))[pad:-pad, pad:-pad]
    latent = np.clip(raw+change[..., None], 0., 255.).astype('f')
    frames = [translate(latent, d) for d in offsets]
    return [np.rint(f).astype('uint8') for f in frames[::2]], sum(frames)/7.

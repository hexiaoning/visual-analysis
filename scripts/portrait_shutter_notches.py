"""Blind shutter estimation from repeated spectral minima on a single aligned crop."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import rfft2, irfft2

RADII = np.linspace(.035, .34, 40, dtype='f')[:, None]
ANGLE = np.arange(72, dtype='f')*np.float32(np.pi/72)


def _pattern(log_power):
    # Remove radial falloff, then attenuate persistent edges across radii.
    y = log_power-log_power.mean(-1, keepdims=True)
    return y-.8*y.mean(-2, keepdims=True)


@lru_cache(maxsize=1)
def _templates():
    lengths = np.arange(4, 33, dtype='f')
    phase = RADII*np.cos(ANGLE)
    raw = np.log(.018+np.sinc(lengths[:, None, None]*phase)**2)
    patterns = _pattern(raw)
    patterns /= np.linalg.norm(patterns, axis=(1, 2), keepdims=True)
    return lengths, np.stack([np.roll(patterns, j, axis=2) for j in range(len(ANGLE))])


def estimate(y, count=3):
    """Return separated (dx, dy, match) hypotheses, up to temporal reversal."""
    if y.shape != (512, 512) or not np.isfinite(y).all() or not 1 <= count <= 5:
        raise ValueError('Expected 512px finite luma and one to five hypotheses')
    window = np.outer(np.hanning(192), np.hanning(192)).astype('f')
    high = y.astype('f')
    high -= cv2.GaussianBlur(high, (0, 0), 4.)
    observations = []
    u = 96+192*RADII*np.cos(ANGLE)
    v = 96+192*RADII*np.sin(ANGLE)
    for top in (96, 176, 256):
        for left in (80, 160, 240):
            tile = high[top:top+192, left:left+192]*window
            freq = cv2.dft(tile, flags=cv2.DFT_COMPLEX_OUTPUT)
            power = np.fft.fftshift((freq*freq).sum(2))
            power = cv2.GaussianBlur(power, (5, 5), 1)
            observations.append(np.log1p(cv2.remap(power, u, v, cv2.INTER_LINEAR)))
    feat = np.median(_pattern(np.stack(observations)), axis=0)
    lengths, templates = _templates()
    scores = np.einsum('ij,abij->ab', feat, templates)/max(np.linalg.norm(feat), 1.e-6)
    result = []
    for k in np.argsort(-scores.ravel(), kind='stable'):
        a, b = np.unravel_index(k, scores.shape)
        vec = lengths[b]*np.array([np.cos(ANGLE[a]), np.sin(ANGLE[a])])
        if all(min(np.linalg.norm(vec-s*p[:2]) for s in (1, -1)) >= 2.5 for p in result):
            result.append(np.array([*vec, scores[a, b]]))
            if len(result) == count:
                break
    return np.stack(result)


def line_path(vector, bend=0.):
    """Four equally spaced times along a constant-acceleration exposure."""
    t = np.linspace(-3/7., 3/7., 4)
    return (t+bend*(t*t-.25))[:, None]*np.asarray(vector)


def transfer(path):
    """Integrate a piecewise linear path over seven short-exposure widths."""
    path = np.asarray(path, dtype='f')
    if path.shape != (4, 2) or not np.isfinite(path).all() or np.max(np.abs(path)) > 64:
        raise ValueError('Expected four bounded planar displacements')
    # Knots are centers of subexposures 1,3,5,7. Extend to both shutter edges.
    nodes = np.vstack([path[0]-.25*(path[1]-path[0]), path,
                       path[-1]+.25*(path[-1]-path[-2])])
    weights = np.array([.5, 2, 2, 2, .5], dtype='f')/7
    mid = (nodes[:-1]+nodes[1:])/2
    mid -= weights@mid
    fx = np.fft.rfftfreq(576).astype('f')[None]
    fy = np.fft.fftfreq(576).astype('f')[:, None]
    response = np.zeros((576, 289), 'complex64')
    for (x, y), (dx, dy), w in zip(mid, np.diff(nodes, axis=0), weights):
        response += w*np.sinc(dx*fx+dy*fy)*np.exp(-2j*np.pi*(x*fx+y*fy))
    return response


def solve(y, paths):
    """Two inverses per path, with noise-dependent suppression of spectral zeros."""
    if y.shape != (512, 512) or not np.isfinite(y).all():
        raise ValueError('Expected finite aligned luma')
    spectrum = rfft2(np.pad(y.astype('f'), 32, mode='reflect'))
    f2 = np.float32(np.fft.fftfreq(576)[:, None]**2+np.fft.rfftfreq(576)[None]**2)
    for path in paths:
        h = transfer(path)
        mag = np.abs(h)**2
        for penalty in (.03+.85*f2, .008+.23*f2):
            gain = (h.conj()-mag)/(mag+penalty)
            delta = irfft2(spectrum*gain*np.exp(-5*f2))[32:-32, 32:-32]
            yield delta.clip(-48., 48.)

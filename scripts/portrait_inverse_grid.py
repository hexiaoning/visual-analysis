"""Blindly recover a bilinear sampling grid on aligned 512 px screen crops."""
import cv2
import numpy as np

from portrait_optical_detail import condition
import portrait_shared_appearance as shared
from portrait_screen_alternatives import luminance, register
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_spectral_source import periodic


def _profile(z):
    # Suppress boundary leakage and average parallel scanlines before the FFT.
    n = len(z)
    a = cv2.GaussianBlur(z, (1, 15), 0, sigmaY=2.)[::3].copy()
    a -= cv2.GaussianBlur(a, (39, 1), 6.)
    a *= np.hanning(n)[None, :]**.4
    freq = np.fft.rfft(a, axis=1)[:, :161]
    freq *= np.exp(-1j*np.pi*np.arange(freq.shape[1])/n)
    freq /= np.sqrt(np.mean(abs(freq)**2, axis=0, keepdims=True)+200.)
    # Half-pixel linear interpolation gives opposite phase at f and s-f.
    curve = np.zeros(161)
    for s in range(26, 161):
        lo = max(6, int(.18*s))
        curve[s] = -(freq[:, lo:s-lo]*freq[:, s-lo:lo:-1]).real.mean()
    return curve


def estimate(raw):
    _check(raw)
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    profiles = np.array([_profile(y), _profile(y.T)])
    combined = profiles.mean(axis=0)
    best = int(combined.argmax())
    if best < 32 or combined[best] < .16 or min(profiles[:, best]) < .08:
        return None
    if not all(profiles.argmax(axis=1) == best):
        return None
    return best


def samples(y, size):
    interp = cv2.resize(np.eye(size, dtype=np.float32), (size, len(y)),
                        interpolation=cv2.INTER_LINEAR)
    left = np.linalg.solve(interp.T @ interp, interp.T)
    return left @ y @ left.T


def _contour(low):
    # Decode bicubically after removing the interpolation footprint. Limit
    # contrast on already sharp observations and cap the added luminance.
    full = cv2.resize(low, (512, 512), interpolation=cv2.INTER_CUBIC)
    base = blur(full, 1.)
    middle = blur(base, 3.4)
    coarse = blur(middle, 5.61)
    diff = base-middle
    energy = float(diff[174:406, 130:380].std())
    strength = float(np.clip(4.65/max(energy, .1), .7, 1.6))
    slope = cv2.magnitude(cv2.Sobel(middle, -1, 1, 0, scale=.125),
                          cv2.Sobel(middle, -1, 0, 1, scale=.125))
    pulse = slope*3.4*np.tanh(2.*diff/np.sqrt(blur(diff**2, 3.4)+1.2))
    boost = 2.35*diff+.89*(middle-coarse)+.32*pulse
    return base+55.*np.tanh(boost*strength/55.)


def _compose(raw, face, size):
    _check(face)
    y = luminance(raw)
    base = _contour(samples(periodic(y), size))
    aligned = register(raw, face)
    pred = luminance(aligned)
    tint = blur(raw.astype(np.float32)-y[..., None], 2.5)
    part = shared._window()
    tone = tint+part[..., None]*.25*(aligned.astype(np.float32)-pred[..., None]-tint)
    delta = pred-base
    out = base+part*.85*(delta-blur(delta, 3.8))
    return _bytes(out[..., None]+tone)


def propose(raw, predict):
    """Return one screened candidate or abstain. No search over references."""
    size = estimate(raw)
    if size is None:
        return None
    pic = _compose(raw, predict(condition(raw)), size)
    stats = shared.measure(raw, pic)
    if not shared.supported(stats):
        return None
    return pic, dict(stats, grid_size=size)

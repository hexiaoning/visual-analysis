"""Learn local frequency responses conditioned on edge autocovariance."""
import cv2
import numpy as np
from scipy.fft import rfft2, irfft2

WINDOW = np.outer(np.hanning(64), np.hanning(64)).astype('f')**.5
F2 = np.float32(np.fft.fftfreq(64)[:, None]**2+np.fft.rfftfreq(64)**2)


def analyze(tiles):
    if tiles.ndim != 3 or tiles.shape[1:] != (64, 64) or not np.isfinite(tiles).all():
        raise ValueError("Expected finite 64px luminance tiles")
    y = tiles.astype('f')
    y -= ((y*WINDOW).sum((1, 2))/WINDOW.sum())[:, None, None]
    return rfft2(WINDOW*y)


def describe(spectrum):
    power = np.abs(spectrum)**2
    features = []
    for sigma in (1., 3.):
        band = power*F2*np.exp(-sigma**2*12*F2)
        corr = np.roll(irfft2(band), (8, 8), axis=(1, 2))
        peak = corr[:, 8:9, 8:9].clip(1.)
        features.extend([(corr[:, :17, :17]/peak).reshape(len(power), -1),
                         .28*np.log(peak.reshape(-1, 1))])
    return np.concatenate(features, axis=1)


def statistics(stack):
    """Each row contains the observation followed by four registered references."""
    if stack.ndim != 4 or stack.shape[1:] != (5, 64, 64):
        raise ValueError("Expected five aligned training patches per row")
    obs = analyze(stack[:, 0])
    refs = np.stack([analyze(x) for x in stack[:, 1:].transpose(1, 0, 2, 3)])
    power = np.abs(obs)**2
    scale = (power*F2).mean((1, 2)).clip(20.)[:, None, None]
    cross = (refs.mean(0)-obs)*obs.conj()
    return describe(obs), power/scale, cross/scale, (np.abs(refs)**2).mean(0)/scale


def responses(tiles, bank, neighbors=32):
    features, power, cross, target = bank
    if not 1 <= neighbors <= len(features):
        raise ValueError("Invalid neighborhood size")
    obs = analyze(tiles)
    q = describe(obs)
    dist = (q*q).sum(1)[:, None]+(features*features).sum(1)-2*(q@features.T)
    ids = np.argpartition(dist, neighbors-1, axis=1)[:, :neighbors]
    def mean(a):
        return np.stack([a[idx].mean(0) for idx in ids])
    xx, xy, yy = map(mean, (power, cross, target))
    ridge = .15+F2*6
    change = xy/(xx+ridge)
    ratio = np.sqrt((yy+ridge)/(xx+ridge)).clip(.65, 3.5)
    # Leave DC unchanged. Filter only frequencies supported by the neighborhood.
    taper = (1-np.exp(-1300*F2))*np.exp(-1.5*F2)
    change *= taper/np.maximum(1., np.abs(change)/3)
    return obs, change, (ratio-1)*taper


def decompose(gray, bank):
    if gray.ndim != 2 or min(gray.shape) < 64 or any(s % 32 for s in gray.shape):
        raise ValueError("Expected luminance with both dimensions divisible by 32")
    h, w = gray.shape
    padded = np.pad(gray, 32, mode='reflect')
    positions = [(y, x) for y in range(0, h+1, 32) for x in range(0, w+1, 32)]
    tiles = np.stack([padded[y:y+64, x:x+64] for y, x in positions])
    obs, c, gain = responses(tiles, bank)
    deltas = irfft2(np.stack([obs*c.real, obs*(1j*c.imag), obs*gain]))*WINDOW
    images = np.zeros((3, h+64, w+64), 'f')
    weight = np.zeros_like(padded, dtype='f')
    for i, (y, x) in enumerate(positions):
        images[:, y:y+64, x:x+64] += deltas[:, i]
        weight[y:y+64, x:x+64] += WINDOW**2
    return images[:, 32:-32, 32:-32]/weight[32:-32, 32:-32]

VARIANTS = ((1, 0, 0), (1, 1, 0), (1, -1, 0), (.5, 0, .5),
            (.75, .75, .25), (.75, -.75, .25), (0, 0, 1),
            (.5, 0, 0), (.5, .5, 0), (.5, -.5, 0), (0, 0, .5),
            (1, 0, .5), (1, 2, .5), (1, -2, .5))


def proposals(parts):
    if parts.ndim != 3 or parts.shape[0] != 3 or not np.isfinite(parts).all():
        raise ValueError("Expected three finite correction maps")
    return np.einsum('kc,chw->khw', np.float32(VARIANTS), parts).clip(-40, 40)

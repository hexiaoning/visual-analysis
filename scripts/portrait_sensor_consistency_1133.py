"""Recover a supported square resize lattice and condition a portrait on its samples."""
from functools import lru_cache

import cv2
import numpy as np

from portrait_display_probes_1115 import byte, gray, smooth
from portrait_screen_carriers_1131 import demodulate


def grid(clean):
    """Check mirrored interpolation aliases against pixel-center resize phase."""
    if clean.shape != (512, 512, 3) or clean.dtype != np.uint8:
        raise ValueError('expected a 512-square BGR crop')
    y = gray(clean)
    taper = np.hanning(512)
    z = np.fft.fft2((y-smooth(y, 8.))*taper[:, None]*taper[None, :])
    def axis(a, n):
        k = np.arange(int(.29*n), int(.49*n))
        v = np.arange(-int(.32*n), int(.32*n)+1)[:, None]
        product = np.conj(a[v, k])*a[v, k-n]
        return np.mean(product/(np.abs(product)+1.))
    scores = []
    for n in range(28, 161):
        phase = np.exp(-1j*np.pi*(1.-n/512.))
        x, y = [float((axis(a, n)*phase).real) for a in (z, z.T)]
        scores.append((min(x, y), n))
    score, n = max(scores)
    other = max(s for s, k in scores if abs(k-n) > 2)
    return (n if score >= .24 and score-other >= .08 else None), score, score-other


@lru_cache(maxsize=20)
def operators(n, sigma):
    if not 28 <= n <= 160 or not .1 <= sigma <= 12:
        raise ValueError('invalid sampling model')
    # Basis images yield the same pixel positions and interpolation as the simulator.
    a = cv2.resize(np.eye(n, dtype='f'), (n, 512), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(a, (1, 0), sigma)
    inv = np.linalg.solve(a.T@a+.002*np.eye(n), a.T).astype('f')
    area = cv2.resize(np.eye(512, dtype='f'), (512, n), interpolation=cv2.INTER_AREA)
    return a, inv, area


def recover(clean, n):
    """Choose a blur width by matching spectral contrast at subcell frequencies."""
    if clean.shape != (512, 512, 3) or clean.dtype != np.uint8:
        raise ValueError('bad screen crop')
    y = gray(clean)
    roi = np.s_[160:413, 112:402]
    middle = float(np.median(y[roi]))
    # Mild inverse-gamma estimate only when the face is strongly underexposed.
    gamma = float(np.clip(middle/102., .48, 1.))
    y = 255.*(y/255.)**gamma
    trials = []
    for fraction in (.18, .26, .34, .42):
        sigma = 512.*fraction/n
        a, inv, _ = operators(n, sigma)
        samples = inv@y@inv.T
        replay = a@samples@a.T
        error = y-replay
        cost = np.mean(np.abs(smooth(error, .12*512/n)[roi]))
        trials.append((float(cost), sigma, samples))
    _, sigma, samples = min(trials, key=lambda row: row[0])
    return samples, sigma, gamma


def proposals(image, prior):
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('invalid prior')
    clean, _ = demodulate(image)
    n, score, margin = grid(clean)
    meta = dict(size=n, score=score, margin=margin)
    if n is None:
        return prior[None], meta
    samples, sigma, gamma = recover(clean, n)
    area = operators(n, sigma)[2]
    meta.update(sigma=sigma, gamma=gamma)
    p = gray(prior)
    measured = area@p@area.T
    # Keep broad shading from the prior when the display response is uncertain.
    delta = samples-measured
    delta -= smooth(delta, max(2., n/10.))
    delta = 36.*np.tanh(delta/36.)
    # Smooth back-projection reduces block boundaries.
    update = np.zeros_like(p)
    for _ in range(5):
        residual = delta-area@update@area.T
        update += cv2.resize(residual, (512, 512), interpolation=cv2.INTER_CUBIC)
    # A second, measurement-only estimate captures edges absent from the prior.
    raw = cv2.resize(samples, (512, 512), interpolation=cv2.INTER_CUBIC)
    raw += cv2.resize(samples-area@raw@area.T, (512, 512), interpolation=cv2.INTER_CUBIC)
    edge = raw-smooth(raw, 1.6)
    out = [prior]
    for fraction in (.6, 1.):
        q = p+fraction*update
        for amount in (0., .75):
            view = q+amount*edge
            out.append(byte(prior.astype('f')+(view-p)[..., None]))
    return np.stack(out), meta


def learned(samples, weights):
    """Predict an 8 by 8 luminance patch inside each sampling cell."""
    n = len(samples)
    if not 28 <= n <= 160 or samples.shape != (n, n) or not np.isfinite(samples).all():
        raise ValueError('invalid samples')
    shapes = [(128, 26), (128,), (128, 128), (128,), (64, 128), (64,)]
    if [w.shape for w in weights] != shapes or not all(np.isfinite(w).all() for w in weights):
        raise ValueError('bad weights')
    padded = np.pad(samples.astype('f'), 2, mode='reflect')
    p = np.lib.stride_tricks.sliding_window_view(padded, (5, 5)).reshape(-1, 25)
    scale = np.sqrt(p.var(1, keepdims=True)+25.)
    center = p[:, 12:13]
    f = np.column_stack([(p-center)/scale, np.full(len(p), n/100., 'f')])
    for i in (0, 2, 4):
        f = f@weights[i].T+weights[i+1]
        if i != 4:
            f = f/(1.+np.exp(-np.clip(f, -50., 50.)))
    cells = (center+scale*f).reshape(n, n, 8, 8).transpose(0, 2, 1, 3)
    return cv2.resize(cells.reshape(n*8, n*8), (512, 512), interpolation=cv2.INTER_CUBIC)


def transfer(image, prior, weights):
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('invalid prior')
    clean, _ = demodulate(image)
    n, score, margin = grid(clean)
    meta = dict(size=n, score=score, margin=margin)
    if n is None:
        return prior[None], meta
    samples, sigma, gamma = recover(clean, n)
    meta.update(sigma=sigma, gamma=gamma)
    p = gray(prior)
    q = learned(samples, weights)
    delta = q-p
    update = smooth(delta, 1.35)-smooth(delta, 24.)
    edge = q-smooth(q, 1.25)
    out = [prior]
    for strength in (.5, 1.):
        for gain in (.5, 1.2):
            out.append(byte(prior.astype('f')+(strength*update+gain*edge)[..., None]))
    return np.stack(out), meta
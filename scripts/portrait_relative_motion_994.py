"""Estimate shutter travel from directional power lost relative to two face priors."""
from functools import lru_cache

import cv2
import numpy as np

from portrait_camera_979 import screen_route, pixels
from portrait_guided_prior_989 import select


def gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected a 512px aligned BGR8 portrait")
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def angular_log(y):
    # Compare directions at fixed radius to remove contrast and isotropic blur.
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(
        (y-y.mean())*np.outer(np.hanning(256), np.hanning(256)))))
    theta = np.arange(36)*np.pi/36
    radius = np.arange(4, 31)[:, None]
    x = (128+radius*np.cos(theta)).astype('f')
    v = (128+radius*np.sin(theta)).astype('f')
    z = cv2.remap(cv2.GaussianBlur(spectrum.astype('f'), (0, 0), 1.25),
                  x, v, cv2.INTER_LINEAR)
    z = np.log(z+1.)
    return z-z.mean(1, keepdims=True)


@lru_cache(maxsize=1)
def library():
    angle, length = np.meshgrid(np.arange(36)*np.pi/36, np.arange(4, 57, 2))
    paths = np.stack([np.cos(angle)*length, np.sin(angle)*length], -1).reshape(-1, 2)
    f = np.fft.fftfreq(256)
    table = []
    for dx, dy in paths:
        response = np.abs(np.sinc(f*dx+f[:, None]*dy))
        table.append(angular_log(np.fft.fftshift(np.fft.ifft2(response).real)*1.e5))
    return paths, np.stack(table)


def estimate(source, priors):
    if len(priors) != 2:
        raise ValueError("Expected two single-image priors")
    def profile(p):
        return angular_log(gray(p)[160:416, 128:384])
    target = profile(source)-np.mean([profile(p) for p in priors], axis=0)
    paths, table = library()
    err = np.minimum((table-target)**2, 1.).mean((1, 2))
    null = np.minimum(target**2, 1.).mean()
    j = int(err.argmin())
    gain = float((null-err[j])/max(null, 1.e-6))
    if gain < .025:
        return np.zeros(2), gain
    return paths[j].copy(), gain


def response(path, skew, size):
    t = np.linspace(-.5, .5, 17)
    weights = (1.+skew*t)/len(t)
    if np.shape(path) != (2,) or not np.isfinite(path).all() or not -2 <= skew <= 2:
        raise ValueError("Expected finite travel and non-negative exposure")
    t -= t@weights
    u = np.fft.rfftfreq(size)*path[0]+np.fft.fftfreq(size)[:, None]*path[1]
    return sum(w*np.exp(-2j*np.pi*a*u) for a, w in zip(t, weights))


def solve(clean, anchor, priors, path):
    """Constrain observable frequencies and use distinct priors near shutter zeros."""
    y, z = gray(clean), gray(anchor)
    def fft(a):
        return np.fft.rfft2(np.pad(a, 64, mode='reflect'))
    f = np.fft.rfftfreq(640)**2+np.fft.fftfreq(640)[:, None]**2
    signal = fft(y)
    base = fft(z)
    seeds = [fft(gray(p)-z) for p in priors]
    out = []
    for skew in (-1.55, 1.55):
        h = response(path, skew, 640)
        power = np.abs(h)**2
        ridge = .035+3.*f
        update = np.conj(h)*(signal-h*base)/(power+ridge)
        for seed in seeds:
            prior = seed*(1.-np.exp(-400.*f))*.34*ridge/(power+ridge)
            correction = np.fft.irfft2((update+prior)*np.exp(-6.*f), s=(640, 640))[64:-64, 64:-64]
            out.append(pixels(anchor.astype('f')+np.clip(correction, -36., 36.)[..., None]))
    return out


def candidates(bank, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected source, anchor and four generated faces")
    clean = screen_route(bank[0])[0]
    path, gain = estimate(clean, bank[2:4])
    pics = np.stack([*bank[:2], *solve(clean, bank[1], bank[4:], path)])
    m = select(clean, pics, [float(detect(p)) for p in pics[2:]])
    return pics, dict(m, path=path.tolist(), gain=gain)

def long_path(source, priors):
    """Fit the direction and extent of longer travel with contrast as a nuisance."""
    if len(priors) != 2:
        raise ValueError("Expected two single-image priors")
    def profile(p):
        return angular_log(gray(p)[160:416, 128:384])
    target = profile(source)-np.mean([profile(p) for p in priors], axis=0)
    paths, table = library()
    weight = (1./np.arange(4, 31))[:, None]
    dot = (table*target*weight).sum((1, 2))
    norm = (table*table*weight).sum((1, 2))
    scale = np.clip(dot/(norm+.001), .1, 1.5)
    improvement = (2.*dot*scale-norm*scale**2)/max(.001, float((target**2*weight).sum()))
    j = int(np.argmax(improvement))
    return paths[j].copy(), float(improvement[j])


def directional(bank, detect):
    """Invert only directional losses on the boundary model's isotropic prediction."""
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected six aligned crops")
    clean = screen_route(bank[0])[0]
    path, gain = long_path(clean, bank[2:4])
    if gain < .025:
        path[:] = 0.
    anchor = bank[1]
    # Do not remove the existing boundary signal via an isotropic data term.
    sharp = solve(anchor, anchor, bank[4:], path)
    pics = np.stack([*bank[:2], *sharp])
    meta = select(clean, pics, [float(detect(p)) for p in pics[2:]])
    return pics, dict(meta, path=path.tolist(), gain=gain)
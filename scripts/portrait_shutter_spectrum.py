"""Fit shutter spectra on overlapping portrait windows without reference images."""
from functools import lru_cache

import cv2
import numpy as np


def _center(a, bins):
    n = np.bincount(bins)
    return a - (np.bincount(bins, a) / np.maximum(n, 1))[bins]


@lru_cache(maxsize=1)
def _templates():
    fy, fx = np.meshgrid(np.fft.fftfreq(128), np.fft.rfftfreq(128), indexing='ij')
    radius = np.hypot(fx, fy)
    mask = (radius >= .059) & (radius <= .16)
    bins = np.rint(radius[mask]*128).astype(int)
    vectors, rows = [], []
    for length in range(6, 23, 2):
        for angle in np.arange(36)*np.pi/36:
            dx, dy = length*np.cos(angle), length*np.sin(angle)
            phase = fx[mask]*dx + fy[mask]*dy
            # Average power over nearby speeds to soften ideal zeros.
            power = sum(np.sinc(v*phase)**2 for v in (.92, 1., 1.08))/3
            rows.append(_center(np.log(.25+power), bins))
            vectors.append((dx, dy))
    return mask, bins, np.array(vectors), np.float32(rows)


def estimate(gray):
    """Return competing shutter displacements ranked by log-power residual."""
    if gray.shape != (512, 512) or gray.dtype != np.uint8:
        raise ValueError("Expected aligned grayscale bytes")
    mask, bins, vectors, rows = _templates()
    window = np.outer(np.hanning(128), np.hanning(128))
    bands = []
    for y in range(128, 321, 48):
        for x in range(64, 321, 64):
            patch = gray[y:y+128, x:x+128].astype(float)
            f = np.fft.rfft2(window*(patch-patch.mean()))
            bands.append(np.abs(f[mask])**2)
    signal = _center(np.log(1+np.median(bands, axis=0)), bins)
    costs = -np.sum(rows*signal.astype('f'), axis=1)/np.linalg.norm(rows, axis=1)
    selected = []
    for i in costs.argsort():
        v = vectors[i]
        if all(min(np.linalg.norm(v-u), np.linalg.norm(v+u)) >= 4 for u in selected):
            selected.append(v.copy())
            if len(selected) == 3:
                break
    return np.stack(selected)


def invert(image, displacement, noise=.025):
    """Regularized line shutter inverse with high frequency roll-off."""
    v = np.asarray(displacement, dtype=float)
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8 or v.shape != (2,)
            or not np.isfinite(v).all() or np.linalg.norm(v) > 40
            or not np.isfinite(noise) or noise <= 0):
        raise ValueError("Invalid portrait or shutter")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    y = np.pad(gray, 32, mode='reflect')
    fy, fx = np.fft.fftfreq(576)[:, None], np.fft.rfftfreq(576)[None, :]
    r = fx**2+fy**2
    response = np.sinc(fx*v[0]+fy*v[1])
    gain = response*(1-response)/(response**2+noise+1.5*r)
    change = np.fft.irfft2(np.fft.rfft2(y)*gain*np.exp(-5*r))[32:-32, 32:-32]
    return np.rint(image+change.clip(-48, 48)[..., None]).clip(0, 255).astype('uint8')

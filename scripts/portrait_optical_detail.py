"""A full-resolution detail hypothesis for diffuse, noisy face crops.

Choose the path without a reference. The contrast correction uses only the
observation. The model contributes registered fine detail and some colour
inside the feathered face region. Neither step estimates identity probability.
"""
import cv2
import numpy as np

import portrait_shared_appearance as shared
from portrait_screen_alternatives import luminance, register
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_spectral_source import periodic


_ROI = np.s_[174:406, 130:380]


def _energy(signal):
    return float(signal[_ROI].std())


def diffuse(raw):
    """Detect broad contours with a noise floor, excluding periodic grids."""
    _check(raw)
    y = luminance(raw)
    clean = periodic(y)
    if _energy(y-clean) >= 1.:
        return False
    a, b, c, d = (blur(clean, s) for s in (.65, 1.5, 3., 6.))
    grain = _energy(clean-a)
    middle = _energy(b-c)
    if grain <= .4 or _energy(a-b) >= 2.55*grain or middle >= 4.:
        return False
    broad = _energy(c-d)
    return (middle < .50*broad or
            (middle < .61*broad and _energy(d-blur(clean, 12.)) > 9.))


def condition(raw):
    """Preserve measured gaze and mouth cues without an extra downsample."""
    _check(raw)
    y = luminance(raw)
    z = blur(periodic(y), 1.8)
    tint = blur(raw.astype(np.float32)-y[..., None], 4.)
    mid = float(np.median(z[_ROI]))
    diff = z-blur(z, 6.)
    value = 139.+np.tanh((z-mid)/123.)*98.+np.tanh(diff/27.)*12.
    cast = np.median(tint[_ROI], axis=(0, 1))
    color = tint*.48+.52*(np.float32([-20., -1., 15.])-cast*.55)
    return _bytes(value[..., None]+color)


def _contour(clean):
    """Increase contrast along measured edges without displacing pixels."""
    radius = 4.5
    z = blur(clean, .37*radius)
    fine = blur(z, .82*radius)
    large = blur(z, 1.67*radius)
    diff = z-fine
    residual = 2.35*diff+.89*(fine-large)
    dx = cv2.Sobel(fine, -1, 1, 0, scale=.125)
    dy = cv2.Sobel(fine, -1, 0, 1, scale=.125)
    slope = np.sqrt(dx*dx+dy*dy+.01)
    normalized = diff/np.sqrt(blur(diff**2, radius)+1.2)
    pulse = slope*radius*np.tanh(2.*normalized)
    return z+46.*np.tanh((residual+.32*pulse)/46.)


def compose(raw, face):
    """No geometry or broad luminance transfer from the generated face."""
    _check(raw)
    _check(face)
    y = luminance(raw)
    baseline = _contour(periodic(y))
    aligned = register(raw, face)
    pred = luminance(aligned)
    tint = blur(raw.astype(np.float32)-y[..., None], 2.5)
    part = shared._window()
    tone = tint+part[..., None]*.25*(aligned.astype(np.float32)-pred[..., None]-tint)
    detail = pred-blur(pred, 3.8)
    source = baseline-blur(baseline, 3.8)
    out = baseline+part*.85*(detail-source)
    return _bytes(out[..., None]+tone)


def propose(raw, predict):
    """Run one extra inference only on diffuse input, and validate its replay."""
    if not diffuse(raw):
        return None
    candidate = compose(raw, predict(condition(raw)))
    stats = shared.measure(raw, candidate)
    if not shared.supported(stats):
        return None
    return candidate, dict(stats, hybrid=True, optical=True)

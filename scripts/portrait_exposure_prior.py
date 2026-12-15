"""Single-crop exposure compensation for weak, resampled facial detail."""
import cv2
import numpy as np

import portrait_shared_appearance as shared
from portrait_inverse_grid import estimate, samples
from portrait_screen_alternatives import luminance, register
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_spectral_source import periodic


_ROI = np.s_[175:400, 127:384]


def _reject_stripes(y):
    """Suppress prominent spectral peaks including low-frequency beats."""
    high = y-blur(y, 4.)
    taper = np.hanning(512).astype(np.float32)
    window = taper[:, None]*taper[None, :]
    ft = cv2.dft(high*window, flags=cv2.DFT_COMPLEX_OUTPUT)
    power = np.sum(ft**2, axis=2)
    f = np.fft.fftfreq(512)*512.
    radius = np.hypot(f[:, None], f[None, :])
    # Compare peaks with a local geometric mean. Never remove DC or shading.
    pad = 32
    padded = np.pad(np.log(1.+power), pad, mode='wrap')
    background = blur(padded, 9.)[pad:-pad, pad:-pad]
    ratio = power/np.exp(background)
    ratio[radius < 18.] = 0.
    score = np.clip(np.log1p(ratio/120.)/3., 0., 1.).astype(np.float32)
    score[ratio < 120.] = 0.
    mask = cv2.dilate(score, np.ones((5, 5), np.uint8))
    ramp = np.clip((radius-13.)/6., 0., 1.).astype(np.float32)
    mask = np.minimum(1., 2.*blur(mask, 1.3))*ramp
    mask = (mask+np.roll(mask[::-1, ::-1], (1, 1), axis=(0, 1)))*.5
    freq = cv2.dft(y-blur(y, 10.), flags=cv2.DFT_COMPLEX_OUTPUT)
    stripes = cv2.idft(freq*mask[..., None], flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return y-stripes


def _field(z, side):
    if side:
        z = cv2.resize(samples(z, side), (512, 512), interpolation=cv2.INTER_CUBIC)
    return blur(z, 1.35 if side else 1.85)


def _weak(y, clean, side):
    """Avoid extra inferences on textured faces and smooth unstructured crops."""
    guide = blur(clean, 1.5)
    mid = blur(guide, 3.7)
    fine = float((guide-mid)[_ROI].std())
    broad = float((mid-blur(guide, 8.))[_ROI].std())
    if broad < 1. or fine > 4.:
        return False
    if side:
        return True
    return fine < .57*broad and float((y-clean)[_ROI].std()) > 1.


def _compensate(raw, z):
    # Estimate channel cast and tonal range from the inner face only.
    lo, mid, hi = np.percentile(z[_ROI], [4, 50, 96])
    gain = float(np.clip(145./max(32., hi-lo), .82, 2.25))
    level = 150.+(z-mid)*gain
    source = raw.astype(np.float32)-luminance(raw)[..., None]
    shade = blur(source, 4.)
    bias = np.median(shade[_ROI], axis=(0, 1))
    chroma = np.float32([-23., -2., 18.])+.34*(shade-bias)
    return level, chroma


def _condition(raw, z):
    value, chroma = _compensate(raw, z)
    diff = value-blur(value, 6.)
    guide = 135.+np.tanh((value-135.)/132.)*108.+np.tanh(diff/24.)*14.
    return _bytes(guide[..., None]+chroma)


def _compose(raw, clean, face):
    _check(face)
    level, chroma = _compensate(raw, clean)
    aligned = register(raw, face)
    pred = luminance(aligned)
    tint = .65*chroma+.35*(aligned.astype(np.float32)-pred[..., None])
    mid = blur(level, 3.7)
    broad = blur(level, 7.5)
    edge = level-mid
    slope = cv2.magnitude(cv2.Sobel(mid, -1, 1, 0, scale=.125),
                          cv2.Sobel(mid, -1, 0, 1, scale=.125))
    pulse = 3.7*slope*np.tanh(2.*edge/np.sqrt(blur(edge**2, 3.7)+1.2))
    boost = 2.35*edge+.89*(mid-broad)+.32*pulse
    contour = level+55.*np.tanh(boost*1.15/55.)
    # Restore fine texture only inside the face, retaining measured contours.
    delta = pred-contour
    value = contour+shared._window()*(delta-blur(delta, 5.))
    return _bytes(value[..., None]+tint)


def propose(raw, predict):
    """Offer one exposure-compensated hypothesis or abstain before display."""
    _check(raw)
    y = luminance(raw)
    clean = _reject_stripes(y)
    side = estimate(raw)
    if not _weak(y, clean, side):
        return None
    # Use the mildly filtered signal for inference. Reconstruct the contours
    # separately so the model is not the sole source of the geometry.
    face = predict(_condition(raw, _field(periodic(y), side)))
    pic = _compose(raw, _field(clean, side), face)
    stats = shared.measure(raw, pic)
    if not shared.supported(stats):
        return None
    return pic, dict(stats, exposure=True, hybrid=True)

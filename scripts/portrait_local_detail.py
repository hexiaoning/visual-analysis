"""Local contour and colour repair for the first, observation-led portrait.

Use the aligned input to choose the correction. Where a facial detail band
has been strongly attenuated, allow a bounded contribution from three
registered predictions. This still produces at most one primary estimate.
"""
import cv2
import numpy as np

import portrait_shared_appearance as shared
from portrait_regional_variants import _weights
from portrait_screen_alternatives import luminance, register
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_source_profile import revise
from portrait_spectral_source import periodic


def _strength(x):
    return float(np.std(x[174:408, 130:380]))


def _tensor(y, width, radius):
    """Trace and eigenvalue gap of the smoothed structure tensor."""
    p = blur(y, width)
    dx = cv2.Sobel(p, -1, 1, 0, scale=.125)
    dy = cv2.Sobel(p, -1, 0, 1, scale=.125)
    xx, yy, xy = (blur(v, radius) for v in (dx*dx, dy*dy, dx*dy))
    return xx+yy, np.sqrt((xx-yy)**2+4*xy*xy)


def _support(y):
    energy, line = _tensor(y, 1.6, 3.2)
    coherence = line/(energy+.5)
    weight = energy/(energy+.6*blur(energy, 14.)+.65)
    return np.clip((.5+.85*coherence)*weight, 0., 1.)


def _faint_contours(y, guide):
    energy, line = _tensor(y, 2., 4.)
    floor = np.mean(energy[174:408, 130:380])
    w = (line+.35*energy)/(energy+floor*2.+.1)
    local = blur(y, 1.1)
    detail = (guide-blur(guide, 7.5))*.45 + (guide-blur(guide, 3.))*.38
    return (local + (guide-y)*np.minimum(w*2.+.1, 1.)
            + (y-local)*np.minimum(w*2., 1.) + w*detail
            + (blur(guide, 2.)-guide)*.52*(1.-w))


def _propose(raw, base):
    mode, picture = revise(raw, base)
    if mode not in ('source', 'soften', 'deblur'):
        return mode, picture
    y = luminance(raw)
    g = luminance(base)
    fine = _strength(blur(g, .65)-blur(g, 2.2))
    grain = _strength(y-blur(y, .65))
    ratio = fine/max(.1, _strength(blur(y, .65)-blur(y, 2.2)))

    def adjust(delta):
        return _bytes(base.astype(np.float32)+delta[..., None])

    # A blanket low pass erases real eye and lip edges in detailed images.
    if mode == 'soften' and fine > 3.:
        return 'retain', adjust(-(1.-_support(g))*.92*(g-blur(g, 2.2)))
    if grain >= 1.:
        return mode, picture
    if ratio < .7 and (mode != 'deblur' or _strength(y) < 35.):
        # A large drop after peak removal suggests a screen carrier.
        signal = periodic(y)
        if _strength(signal-blur(signal, .65)) < grain*.97 or (grain >= .6 and ratio < .5):
            return mode, picture
        mid = blur(g, 2.2)
        delta = .55*(g-mid)+.67*(mid-blur(g, 7.8))
        return 'weak', adjust(_support(g)*delta)
    if ratio > 1.5:
        if fine > 3.:
            mid = blur(g, 2.2)
            return 'strong', adjust(-.25*(mid-blur(g, 7.8))-.75*(g-mid))
        if grain < .3:
            tint = blur(raw.astype(np.float32)-y[..., None], 2.75)
            return 'faint', _bytes(tint+_faint_contours(y, g)[..., None])
    return mode, picture


def _consensus(raw, picture, faces):
    """Transfer local luminance only. Never let a single prediction vote alone."""
    registered = [luminance(register(raw, v)) for v in faces]
    median = np.median(registered, axis=0)
    src = luminance(picture)
    filt = blur(median, 1.1)
    prior = filt-blur(filt, 5.)
    known = src-blur(src, 5.)
    gain = np.sqrt((blur(known*known, 10.)+1.5)/(blur(prior*prior, 10.)+2.))
    delta = prior*np.clip(gain, .25, 1.6)-known
    eyes, _, mouth = _weights()
    return _bytes(picture.astype(np.float32)+(.32*(eyes+mouth)*delta)[..., None])


def _low(x, radius):
    small = cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)
    smoothed = cv2.resize(blur(small, radius), (512, 512), interpolation=cv2.INTER_CUBIC)
    # OpenCV drops the last dimension when there is just one channel.
    return smoothed.reshape(x.shape)


def _colour_field(raw):
    y = blur(luminance(raw), 2.)
    tint = blur(raw.astype(np.float32), 2.)-y[..., None]
    a = _low(y, 8.)
    b = _low(tint, 8.)
    variance = _low(y*y, 8.)-a*a
    slope = (_low(y[..., None]*tint, 8.)-a[..., None]*b)/(variance[..., None]+180.)
    return y, tint, b+slope*(y-a)[..., None]


def suppress_stripes(raw, picture):
    """Remove a dominant periodic chroma component with local phase tracking."""
    _check(raw)
    _check(picture)
    y, tint, env = _colour_field(raw)
    window = np.hanning(320).astype(np.float32)
    taper = window[:, None]*window[None, :]
    red = (tint-env)[128:448, 96:416, 2]
    power = np.abs(np.fft.rfft2(red*taper))
    a, b = np.indices(power.shape)
    radius = np.hypot(np.minimum(a, 320-a), b)
    power[(radius < 2.5) | (radius > 26)] = 0.
    i, j = np.unravel_index(power.argmax(), power.shape)
    amplitude = float(power[i, j]*2./taper.sum())
    if amplitude < 5. or amplitude < .60*float(red.std()):
        return picture
    if i > 160:
        i -= 320
    row, col = np.indices(y.shape, dtype=np.float32)
    phase = (2*np.pi/320.)*(row*i+col*j)
    width = max(3., 36./np.hypot(i, j))
    waves = [v.astype(np.float32)[..., None] for v in (np.cos(phase), np.sin(phase))]

    def harmonic(signal):
        return sum(w*_low(signal*w, width) for w in waves)*2.

    residual = picture.astype(np.float32)-luminance(picture)[..., None]
    comp = harmonic(residual-env)
    light = harmonic((y-blur(y, 12.))[..., None])
    support = np.clip((np.abs(comp[..., 2])+np.abs(comp[..., 0]))/8., 0., 1.)
    delta = comp+np.clip(.65*light, -12, 12)*support[..., None]
    return _bytes(picture.astype(np.float32)-np.clip(delta, -26., 26.))


def select_source(raw, base, usable, faces):
    """Keep each step only if it passes the same input-only acceptance tests."""
    mode, picture = _propose(raw, base)
    if picture is None or (mode == 'source' and not usable):
        return None
    stats = shared.measure(raw, picture)
    if not shared.supported(stats):
        if not usable:
            return None
        stats = shared.measure(raw, base)
        if not shared.supported(stats):
            return None
        mode, picture = 'source', base

    hybrid = False
    if mode in ('weak', 'faint') and len(faces) == 3:
        candidate = _consensus(raw, picture, faces)
        check = shared.measure(raw, candidate)
        if shared.supported(check):
            picture, stats, hybrid = candidate, check, True

    corrected = suppress_stripes(raw, picture)
    if corrected is not picture:
        check = shared.measure(raw, corrected)
        if shared.supported(check):
            picture, stats = corrected, check
    return picture, dict(stats, hybrid=hybrid)

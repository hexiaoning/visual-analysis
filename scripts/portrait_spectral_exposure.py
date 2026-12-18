"""Estimate one exposure per input and condition sharp proposals on its visible bands.

The aligned capture contains sub-cell evidence discarded by 32px generation.
This path is for camera photos, not exact block-mean inversion. A candidate
and its replay are returned together. No reference frame enters the fit.
"""
import cv2
import numpy as np


def _check(pic):
    if not isinstance(pic, np.ndarray) or pic.dtype != np.uint8 or pic.shape != (512, 512, 3):
        raise ValueError('Expected a 512x512 aligned BGR8 image')


def _frequencies(n):
    return np.fft.rfftfreq(n)[None, :], np.fft.fftfreq(n)[:, None]


def _kernel(x, y, length, angle, sigma):
    """Centered uniform motion during exposure plus an isotropic optical blur."""
    u = x*np.cos(angle)+y*np.sin(angle)
    return np.sinc(length*u)*np.exp(-2.*(np.pi*sigma)**2*(x*x+y*y))


def _spectrum(pic):
    # Estimate contrast on a face-centered window. Never use the border
    # between a generated face and the unmodified scene to infer motion.
    q = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)[112:432, 96:416].astype(float)
    w = np.hanning(len(q))
    window = np.outer(w, w)
    return np.abs(np.fft.rfft2((q-np.sum(q*window)/window.sum())*window))**2


def estimate(observed, proposals):
    """Fit the angular loss of power using medians across all proposals."""
    _check(observed)
    if not 1 <= len(proposals) <= 48:
        raise ValueError('Expected one to 48 proposals')
    for image in proposals:
        _check(image)
    x, y = _frequencies(320)
    radius = np.hypot(x, y)
    mask = (radius >= 1./56) & (radius <= 1./7)
    x, y, radius = x.repeat(320, 0)[mask], y.repeat(161, 1)[mask], radius[mask]
    # Smooth noisy spectral estimates in narrow polar cells. Orientation
    # is modulo pi because real images have Hermitian spectra.
    sector = np.floor((np.arctan2(y, x)*12./np.pi+.5) % 12).astype(int)
    band = np.minimum(7, (np.log(radius*56)*(8./np.log(8.))).astype(int).clip(0))
    cell = band*12+sector
    count = np.bincount(cell, minlength=96)
    usable = count >= 4

    def average(a):
        return np.bincount(cell, weights=a, minlength=96)[usable]/count[usable]

    observed_power = average(_spectrum(observed)[mask])
    prior = np.median([average(_spectrum(p)[mask]) for p in proposals], axis=0)
    if min(observed_power.sum(), prior.sum()) < 1.e-6:
        raise ValueError('Insufficient image structure')
    # Clamp division near the high-frequency noise floor. The lowest
    # octave adjusts only the common contrast, not the motion direction.
    contrast = np.median((observed_power[:12]+1.)/(prior[:12]+1.))
    ratio = (observed_power+1.)/(prior+1.)/np.clip(contrast, .6, 1.65)
    target = np.log(np.clip(ratio, .008, 2.))
    trials = []
    for length in (0., 4., 8., 12., 16., 20., 24., 28.):
        for degrees in range(0, 180, 15 if length else 180):
            for sigma in (.65, 1.4, 2.3, 3.4):
                h = _kernel(x, y, length, np.deg2rad(degrees), sigma)
                error = np.log(.008+average(h*h))-target
                loss = np.mean(np.sqrt(.09+error**2)-.3)
                trials.append((float(loss), length, degrees, sigma))
    loss, length, degrees, sigma = min(trials)
    return dict(length=length, degrees=degrees, sigma=sigma, loss=loss)


_PAD = 48
_N = 512+2*_PAD


def _transform(q):
    border = np.pad(q.astype(float), ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='reflect')
    return np.fft.rfft2(border, axes=(0, 1))


def _image(z):
    q = np.fft.irfft2(z, s=(_N, _N), axes=(0, 1))
    return np.clip(np.rint(q[_PAD:-_PAD, _PAD:-_PAD]), 0, 255).astype('u1')


class Exposure:
    """A fixed, common observation operator for comparing hypotheses."""
    def __init__(self, length, degrees, sigma):
        values = np.asarray([length, degrees, sigma], float)
        if (values.shape != (3,) or not np.isfinite(values).all()
                or not 0 <= length <= 32 or not 0 <= degrees < 180 or not .25 <= sigma <= 6):
            raise ValueError('Invalid exposure parameters')
        x, y = _frequencies(_N)
        h = _kernel(x, y, length, np.deg2rad(degrees), sigma)
        # Nyquist coefficients are self-conjugate along one axis.
        h[_N//2] = 0.
        h[:, -1] = 0.
        self.h = h[:, :, None]
        # Minimize the replay residual plus a frequency-dependent
        # penalty on leaving the proposal. Limit gain near motion zeros.
        regularizer = .012+.85*(x*x+y*y)
        self.gain = (h/(h*h+regularizer)).clip(-2.4, 2.4)[:, :, None]

    def replay(self, face):
        _check(face)
        return _image(self.h*_transform(face))

    def fuse(self, observed, proposals):
        _check(observed)
        data = _transform(observed)
        for proposal in proposals:
            _check(proposal)
            x = _transform(proposal)
            yield _image(x+self.gain*(data-self.h*x))


def condition(observed, proposals):
    """Keep candidate IDs so an inconsistent replay can be inspected."""
    settings = estimate(observed, proposals)
    model = Exposure(settings['length'], settings['degrees'], settings['sigma'])
    results = []
    roi = np.s_[144:416, 112:400]
    for i, face in enumerate(model.fuse(observed, proposals)):
        replay = model.replay(face)

        def error(p):
            return float(np.sqrt(np.mean((observed[roi].astype(float)-p[roi])**2)))

        results.append((face, replay, dict(index=i, before=error(model.replay(proposals[i])),
                                           after=error(replay))))
    return results, settings

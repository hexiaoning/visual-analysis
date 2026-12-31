"""Estimate a common blur response across independent portrait renderings."""
import cv2
import numpy as np


def _luma(p):
    return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')


def response(observed, priors):
    """Fit a symmetric attenuating transfer on overlapping face patches."""
    if (observed.shape != (512, 512, 3) or observed.dtype != np.uint8
            or priors.shape != (3, 512, 512, 3) or priors.dtype != np.uint8):
        raise ValueError("Expected one observation and three aligned BGR8 proposals")
    hann = np.hanning(96).astype('f')
    window = hann[:, None]*hann[None, :]

    def spectrum(pic):
        y = _luma(pic)
        high = y-cv2.GaussianBlur(y, (0, 0), 10.)
        views = np.lib.stride_tricks.sliding_window_view(high, (96, 96))
        return np.fft.fft2(views[116:350:40, 88:350:40]*window)

    src = spectrum(observed)
    predictors = np.stack([spectrum(p) for p in priors])
    auto = (np.abs(predictors)**2).mean((0, 1, 2))
    cross = (src*predictors.conj()).real.mean((0, 1, 2))

    def smooth(a):
        return cv2.GaussianBlur(np.pad(a, 3, mode='wrap'), (7, 7), 1.15)[3:-3, 3:-3]

    ratio = np.clip(smooth(cross)/(smooth(auto)+1.), 0., 1.)
    # Interpolate on a periodic FFT grid and preserve the observed DC level.
    f = np.fft.fftfreq(576).astype('f')
    u, v = np.meshgrid(f*96, f*96)
    h = cv2.remap(ratio.astype('f'), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    low = np.exp(-(u*u+v*v)/8.)
    return low+(1.-low)*h


def project(observation, prior, h, penalty, *, cutoff=None):
    """Regularized inverse correction toward measured frequencies."""
    if h.shape != (576, 576) or not np.isfinite(h).all() or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Invalid response or penalty")

    def transform(pic):
        return np.fft.fft2(np.pad(_luma(pic), 32, mode='reflect'))

    obs, y = transform(observation), transform(prior)
    gain = h/(h*h+penalty)
    if cutoff is not None:
        if not 0 < cutoff <= .5:
            raise ValueError("Invalid cutoff in cycles per pixel")
        f = np.fft.fftfreq(576)
        radius = np.hypot(f[:, None], f[None, :])
        gain = np.minimum(gain, 1.)*np.exp(-(radius/cutoff)**4)
    residual = (obs-h*y)*gain
    correction = np.fft.ifft2(residual).real[32:-32, 32:-32]
    base = prior.astype('f')
    chroma = observation.astype('f')-base
    chroma -= cv2.cvtColor(chroma, cv2.COLOR_BGR2GRAY)[..., None]
    out = base+correction[..., None]+.7*cv2.GaussianBlur(chroma, (0, 0), 5.)
    return np.rint(out).clip(0, 255).astype(np.uint8)


def lifted(pic):
    """A luminance-only rendering for dark, color-clipped captures."""
    y = _luma(pic)
    y = np.sqrt(y+4.)
    lo, hi = np.percentile(y[154:412, 112:400], (2, 98))
    y = np.clip((y-lo)*180./max(hi-lo, 1.)+45., 0, 255)
    return cv2.cvtColor(np.rint(y).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def shadow_input(image, sigma=2.8):
    """Reduce screen texture and lift compressed shadows before generation."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8 or not .5 <= sigma <= 8:
        raise ValueError("Expected a BGR8 face crop and bounded smoothing")
    y = cv2.GaussianBlur(image.astype('f'), (0, 0), sigma)
    t = np.log(8.+(.65*y[:, :, 2]+.35*cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)))
    lo, hi = np.percentile(t[163:409, 128:384], (4, 96))
    values = np.clip((t-lo)*118./max(.1, hi-lo)+82., 38, 225)
    return cv2.cvtColor(np.rint(values).astype('uint8'), cv2.COLOR_GRAY2BGR)

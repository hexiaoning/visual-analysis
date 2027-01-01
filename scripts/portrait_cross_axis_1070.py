"""Directional detail transfer from better-preserved axes of a single exposure."""
import cv2
import numpy as np


def profile(y):
    """Median spectral amplitude per orientation relative to the coarse band."""
    f = np.fft.fftfreq(256)
    radius = np.hypot(f[:, None], f)
    angle = np.arctan2(f[:, None], f)
    sector = np.rint(angle*12/np.pi).astype(int) % 12
    w = np.outer(np.hanning(256), np.hanning(256))
    patches = [y[c-128:c+128, 128:384] for c in (236, 348)]
    spectra = [abs(np.fft.fft2((patch-patch.mean())*w)) for patch in patches]
    mag = np.mean(spectra, axis=0)*radius**1.4
    bands = np.array([[np.median(mag[(sector == i) & (radius >= lo) & (radius < hi)])
                       for i in range(12)] for lo, hi in
                      ((.02, .055), (.055, .10), (.10, .17), (.17, .26))])
    return np.log(bands[1:]+1)-np.log(bands[:1]+1)


def recover(pic):
    """Smooth angular and radial gain, plus an equal-RMS isotropic control."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    p = profile(y)
    deficit = np.percentile(p, 80, axis=1, keepdims=True)-p
    gain = np.clip(np.expm1(deficit), 0, 3)
    gain = .6*gain+.2*(np.roll(gain, 1, 1)+np.roll(gain, -1, 1))
    f = np.fft.fftfreq(576)
    radius = np.hypot(f[:, None], f)
    theta = np.arctan2(f[:, None], f)*12/np.pi
    angle = np.floor(theta).astype(int)
    frac = theta-angle
    knots = [.025, .075, .135, .205, .30]
    filt = np.zeros_like(radius)
    for i, row in enumerate(gain):
        radial = np.interp(radius, knots, np.eye(5)[i+1])
        filt += radial*((1-frac)*row[angle % 12]+frac*row[(angle+1) % 12])
    change = np.fft.ifft2(np.fft.fft2(np.pad(y, 32, mode='reflect'))*filt).real[32:-32, 32:-32]
    control = cv2.GaussianBlur(y, (0, 0), .85)-cv2.GaussianBlur(y, (0, 0), 3.)
    control *= np.linalg.norm(change)/max(float(np.linalg.norm(control)), 1.e-6)

    def apply(delta):
        return np.clip(np.rint(pic+24*np.tanh(delta[..., None]/24)), 0, 255).astype('uint8')

    return apply(change), apply(control)
"""Single-image inversion with unequal exposure weights and phase uncertainty."""
import cv2
import numpy as np

from portrait_shutter_spectrum import estimate


def asymmetric_views(image, direction):
    """Infer a centered exposure and two possible endpoints for one line path."""
    v = np.asarray(direction, float)
    if (image.dtype != np.uint8 or image.shape != (512, 512, 3)
            or v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) > 40):
        raise ValueError("Expected a 512px BGR8 crop and a short finite displacement")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    pad = np.pad(gray, 32, mode='reflect')
    fy, fx = np.fft.fftfreq(576)[:, None], np.fft.rfftfreq(576)[None, :]
    phase = np.pi*(fx*v[0]+fy*v[1])
    power = fx**2+fy**2
    flat = np.sinc(phase/np.pi)
    # Integral of u * exp(-i phase u) / 2 on [-1,1].
    ramp = np.divide(np.cos(phase)-flat, phase, out=np.zeros_like(flat),
                     where=np.abs(phase) > 1.e-7)
    signal = np.fft.rfft2(pad)
    for slope in (0., .94, -.94):
        kernel = flat+1j*slope*ramp
        # Ridge toward the observation, not toward zero, in spectral nulls.
        noise = .026+.85*power
        gain = (kernel.conj()+noise)/(abs(kernel)**2+noise)
        change = signal*(gain-1)*np.exp(-3*power)
        delta = np.fft.irfft2(change)[32:-32, 32:-32]
        yield np.rint(image+delta.clip(-56, 56)[..., None]).clip(0, 255).astype('uint8')


def propose(image):
    paths = estimate(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    return [p for path in paths for p in asymmetric_views(image, path)], paths

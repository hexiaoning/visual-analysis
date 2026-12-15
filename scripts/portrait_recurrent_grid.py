"""Screen-camera frequency cues for single-frame 512 pixel portrait research."""
import cv2
import numpy as np
from scipy.fft import rfft2, irfft2
from portrait_screen_hypotheses import _check, _bytes, blur, expose
from portrait_screen_alternatives import condition


def repeated_grid(image):
    """Estimate a transfer mask from narrow peaks recurrent across local views.

    Measure only on the supplied image. The result is a generator condition.
    Always retain the original pixels for alignment and final replay scoring.
    """
    _check(image)
    x = image.astype(np.float32)
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    high = y - blur(y, 3.)
    window = np.hanning(128).astype(np.float32)
    taper = np.outer(window, window)
    blocks = np.stack([high[r:r+128, c:c+128]*taper
                       for r in range(0, 385, 64) for c in range(0, 385, 64)])
    amplitude = np.abs(rfft2(blocks))
    envelope = np.log1p(amplitude/12.)
    yy, xx = np.meshgrid(np.fft.fftfreq(128), np.fft.rfftfreq(128), indexing='ij')
    bins = np.rint(np.hypot(yy, xx)*128).astype(int)
    # A row of horizontal edges is not by itself a grid. Compare peaks to
    # the median and check their local prominence across different windows.
    med = np.stack([np.median(envelope[:, bins == i], axis=1)
                    for i in range(bins.max()+1)], axis=1)
    excess = envelope - med[:, bins]
    local = np.stack([blur(v, 3.) for v in excess])
    score = np.minimum(excess, excess-local)
    recurrent = np.mean(score > 1.2, axis=0).astype(np.float32)
    weight = np.clip((recurrent-.12)/.32, 0., 1.) * np.clip((bins-9.)/5., 0., 1.)
    weight = cv2.dilate(weight.astype(np.float32), np.ones((3, 3), np.uint8))
    # Mirror at the real-FFT boundaries. Adjacent positive/negative vertical
    # frequency rows on the zero and Nyquist columns form conjugate pairs.
    weight = np.maximum(weight, np.roll(weight[::-1], 1, axis=0))
    weight = blur(weight, .72)
    f = np.arange(1024, dtype=np.float32)/8
    u, v = np.meshgrid(f[:513], f)
    mask = cv2.remap(weight, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ext = np.pad(x, ((256, 256), (256, 256), (0, 0)), mode='symmetric')
    z = irfft2(rfft2(ext, axes=(0, 1))*(1.-mask[..., None]), s=ext.shape[:2], axes=(0, 1))
    clean = z[256:768, 256:768]
    return _bytes(clean), float(np.mean(mask**2))


def relight(clean):
    """Compress global exposure and keep a spatially varying illumination estimate."""
    x = blur(clean.astype(np.float32), 1.55)
    roi = np.s_[184:398, 145:369]
    shade = blur(x, 24.)
    mid = np.median(x[roi], axis=(0, 1))
    normalized = (x + 24.) / (shade + 24.)
    lift = np.clip(128./(mid+18.), .72, 1.85)
    neutral = (x-mid)*lift + np.float32([113, 134, 159])
    tone = normalized*np.float32([109, 130, 156])
    return _bytes(.58*neutral+.42*tone)


def generate(image, predict):
    """One observation, four input conditions, no cross-image retrieval."""
    clean, strength = repeated_grid(image)
    light = expose(image, 48)
    flat = condition(image)
    for name, x, flip in (('tone', light, False), ('illumination', flat, True),
                          ('mixed', cv2.addWeighted(light, .42, flat, .58, 0.), False),
                          ('grid', relight(clean), False)):
        face = cv2.flip(predict(cv2.flip(x, 1)), 1) if flip else predict(x)
        _check(face)
        yield name, face, strength

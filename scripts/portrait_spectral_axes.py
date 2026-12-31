"""Four local blur axes and independent sign choices from one aligned crop."""
from itertools import product
import cv2
import numpy as np

CENTERS = ((192, 236), (320, 236), (256, 312), (256, 374))


def blur_axis(patch):
    """Estimate the direction with greatest relative high frequency loss."""
    if patch.shape != (128, 128) or not np.isfinite(patch).all():
        raise ValueError("Expected a finite 128 pixel square")
    w = np.hanning(128)
    win = np.outer(w, w)
    mag = np.abs(np.fft.fft2((patch-(patch*win).sum()/win.sum())*win))
    f = np.fft.fftfreq(128)
    u, v = np.meshgrid(f, f)
    r = np.hypot(u, v)
    angle = np.arctan2(v, u)
    bands = []
    for lo, hi in ((.025, .075), (.105, .20)):
        m = (r >= lo) & (r < hi)
        phi = angle[m]
        value = np.log1p(mag[m]*r[m]/20)
        basis = np.stack((np.cos(2*phi), np.sin(2*phi)), 1)
        bands.append(2*(value-value.mean())@basis/len(value))
    x, y = bands[0]-bands[1]
    a = .5*np.arctan2(y, x)
    return np.array([np.cos(a), np.sin(a)])*min(9., 14*np.hypot(x, y))


def generate(image, *, strength=.25, sharpen=False):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned 512 BGR bytes")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Invalid motion strength")
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    y, x = np.mgrid[0:512, 0:512].astype('f')
    weights, axes = [], []
    for u, v in CENTERS:
        axes.append(blur_axis(luma[v-64:v+64, u-64:u+64]))
        weights.append(np.exp(-.5*(((x-u)/48)**2+((y-v)/35)**2)))
    weights = np.stack(weights)
    weights /= np.maximum(.66, weights.sum(0))
    axes = np.asarray(axes, dtype='f')
    # Use the sign-independent second difference to counter local blur.
    mid = image
    if sharpen:
        band = cv2.GaussianBlur(luma, (0, 0), 1.1)
        restored = luma+.6*(band-cv2.GaussianBlur(band, (0, 0), 3.5))
        for (dx, dy), w in zip(axes, weights):
            def side(t):
                return cv2.remap(band, x+t*dx, y+t*dy, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
            restored += .5*w*(2*band-side(.7)-side(-.7))
        mid = np.clip(np.rint(image+(restored-luma)[..., None]), 0, 255).astype('uint8')
    axes *= strength
    pictures = [image, mid]
    for signs in product((-1, 1), repeat=4):
        dx, dy = np.einsum('kij,kd->dij', weights, axes*np.float32(signs)[:, None])
        pictures.append(cv2.remap(mid, x+dx, y+dy, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(pictures), axes

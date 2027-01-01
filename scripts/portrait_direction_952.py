"""Estimate a directional blur ellipse from edge widths in one aligned portrait."""
import cv2
import numpy as np

from portrait_screen_951 import prepare, replay


def estimate(y):
    """Fit squared width versus normal direction using narrow, persistent edges."""
    if y.shape != (512, 512) or not np.isfinite(y).all():
        raise ValueError("Expected a finite 512px luminance image")

    def gradients(s):
        q = cv2.GaussianBlur(y.astype('f'), (0, 0), s)
        return np.stack([cv2.Sobel(q, -1, j, 1-j, scale=.125)
                         for j in (1, 0)], -1)[144:432, 112:400]

    a, b = gradients(1.), gradients(4.)
    u, v = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    strong = (v > max(1., np.percentile(v, 75))) & (np.sum(a*b, 2) > .94*u*v)
    peaks = (u >= .97*cv2.dilate(u, np.ones((3, 3), np.uint8)))
    # For an ideal step, squared peak ratio is (variance + 16)/(variance + 1).
    ratio = np.square(u/np.maximum(v, .01))
    variance = np.clip(15./np.maximum(.4, ratio-1.)-1., .16, 25.)
    angle = np.arctan2(b[..., 1], b[..., 0]) % np.pi
    bins = (angle*12/np.pi).astype(int) % 12
    design, values = [], []
    for j in range(12):
        mask = strong & peaks & (bins == j)
        if mask.sum() < 12:
            continue
        t = (j+.5)*np.pi/12
        design.append([1., np.cos(2*t), np.sin(2*t)])
        values.append(np.percentile(variance[mask], 30))
    if len(values) < 4:
        return np.eye(2, dtype='f')*np.median(values or [0.])
    base, c, s = np.linalg.lstsq(design, values, rcond=None)[0]
    eig, vec = np.linalg.eigh([[base+c, s], [s, base-c]])
    return ((vec*np.clip(eig, .16, 20.))@vec.T).astype('f')


def recover(source):
    """Return three bounded deconvolutions at increasing gain."""
    prepared, info = prepare(source)
    if info['exponent'] < 1.:
        prepared = 255.*(prepared.astype('f')/255.)**(1./info['exponent'])
    base = source.astype('f')
    guide = base+info['suppression']*(prepared.astype('f')-base)
    y = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
    cov = estimate(y)
    padded = cv2.copyMakeBorder(y, 64, 64, 64, 64, cv2.BORDER_REFLECT)
    freq = np.fft.rfft2(padded)
    fy = np.fft.fftfreq(640)[:, None]
    fx = np.fft.rfftfreq(640)[None, :]
    power = cov[0, 0]*fx*fx+2*cov[0, 1]*fx*fy+cov[1, 1]*fy*fy
    h = np.exp(-2*np.pi**2*np.maximum(power, 0.))
    local = cv2.boxFilter(y, -1, (17, 17))
    amplitude = np.sqrt(np.maximum(cv2.boxFilter(y*y, -1, (17, 17))-local*local, 0.))
    limit = np.clip(.85*amplitude, 1., 30.)
    result = []
    for reg in (.33, .11, .035):
        gain = np.maximum((1.+reg)*h/(h*h+reg)-1., 0.)
        delta = np.fft.irfft2(freq*gain)[64:-64, 64:-64].astype('f')
        out = guide+(limit*np.tanh(delta/limit))[..., None]
        result.append(replay(source, np.rint(out).clip(0, 255).astype(np.uint8)))
    return np.stack(result), cov


def fuse(source, guide, restored):
    """Compare directional deconvolution with full and contour-limited neural output."""
    a = guide.astype('f')
    delta = restored.astype('f')-a
    hi = delta-cv2.GaussianBlur(delta, (0, 0), 1.5)
    combined = a+.85*hi
    return np.stack([replay(source, guide), replay(source, np.rint(combined).clip(0, 255).astype(np.uint8)),
                     replay(source, restored)])

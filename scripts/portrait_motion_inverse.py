"""Single-exposure motion probes for aligned 512-pixel portraits."""
import cv2
import numpy as np

from portrait_screen_hypotheses import _check


def structural_band(pic):
    _check(pic)
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(y, (0, 0), 3.) - cv2.GaussianBlur(y, (0, 0), 11.)


def offset(anchor, moving, *, outer=False):
    """Find the displacement of the moving face relative to the anchor."""
    if anchor.shape != (512, 512) or moving.shape != anchor.shape:
        raise ValueError("Expected two aligned structural bands")
    patch = anchor[142:450, 94:418]
    area = moving[118:474, 70:442]
    if outer:
        # Exclude the four gradient scoring patches, plus a small margin.
        mask = np.ones(patch.shape, np.uint8)
        mask[42:284, 26:298] = 0
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCORR_NORMED, mask=mask)
    else:
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCORR_NORMED)
    scores[~np.isfinite(scores)] = -1
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < .25 or min(x, y, 48-x, 48-y) == 0:
        return (0., 0.)

    def refine(a, b):
        denom = 2*peak-float(a)-float(b)
        return float(.5*(float(b)-float(a))/denom) if denom > 1.e-7 else 0.

    return (x-24+refine(scores[y, x-1], scores[y, x+1]),
            y-24+refine(scores[y-1, x], scores[y+1, x]))


def translate(image, displacement):
    dx, dy = displacement
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]),
                          (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def inverse_detail(raw, path):
    """Regularized inversion of a four-point shutter path, returning luma detail."""
    _check(raw)
    path = np.asarray(path, dtype=np.float64)
    if path.shape != (4, 2) or not np.isfinite(path).all() or np.max(np.abs(path)) > 24:
        raise ValueError("Expected four bounded offsets")
    weights = np.array([1., 2., 2., 1.])/6.
    path = path - weights @ path
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    spectrum = np.fft.rfft2(np.pad(y, 32, mode='edge'))
    fy = np.fft.fftfreq(576)[:, None]
    fx = np.fft.rfftfreq(576)[None, :]
    response = sum(w*np.exp(-2j*np.pi*(dx*fx+dy*fy))
                   for w, (dx, dy) in zip(weights, path))
    freq = fx**2+fy**2
    penalty = .055+3.*freq
    gain = (response.conj()-np.abs(response)**2)/(np.abs(response)**2+penalty)
    delta = np.fft.irfft2(spectrum*gain*np.exp(-6.*freq))[32:-32, 32:-32]
    return np.clip(delta, -18., 18.).astype(np.float32)

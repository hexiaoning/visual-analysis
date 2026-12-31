"""Single-exposure detail transfer along estimated short-exposure motion."""
import cv2
import numpy as np


def balance(raw, residuals):
    """Project four luma increments onto a zero-mean trapezoidal exposure.

    Use one common scale per pixel to avoid saturation in any RGB channel.
    Quantize symmetric pairs with opposite errors on their pair sums.
    """
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8
            or residuals.shape != (4, 512, 512) or not np.isfinite(residuals).all()):
        raise ValueError("Expected BGR8 and four finite residual planes")
    r = residuals.astype(np.float64)
    r -= (r[0]+2*r[1]+2*r[2]+r[3])/6.
    lo = -raw.min(2).astype(float)
    hi = 255.-raw.max(2)
    scale = np.minimum(hi/np.maximum(r.max(0), 1.e-9),
                       -lo/np.maximum(-r.min(0), 1.e-9))
    r *= np.minimum(1., scale)
    # Inner sum must also permit an outer sum of exactly -2 times its value.
    inner = np.clip(np.rint(r[1]+r[2]), np.maximum(2*lo, -hi), np.minimum(2*hi, -lo))
    quant = np.empty_like(r)
    for i, j, total in ((1, 2, inner), (0, 3, -2*inner)):
        x = np.rint((r[i]-r[j]+total)*.5)
        quant[i] = np.clip(x, np.maximum(lo, total-hi), np.minimum(hi, total-lo))
        quant[j] = total-quant[i]
    return (raw + quant[..., None]).astype(np.uint8)


def transported(raw, states, prior):
    """Move the observed-to-prior detail residual with each temporal state."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8
           for p in (raw, prior, *states)) or len(states) != 4:
        raise ValueError("Expected six aligned BGR8 images")
    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    src = gray(raw)
    diff = gray(prior).astype(np.float32) - src
    band = cv2.GaussianBlur(diff, (0, 0), .85) - cv2.GaussianBlur(diff, (0, 0), 4.)
    y, x = np.indices(src.shape, dtype=np.float32)
    moved = []
    for state in states:
        field = cv2.calcOpticalFlowFarneback(gray(state), src, None, .5, 3, 31, 4, 7, 1.5, 0)
        field = np.clip(cv2.GaussianBlur(field, (0, 0), 3.), -12., 12.)
        moved.append(cv2.remap(band, x+field[..., 0], y+field[..., 1],
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(moved)

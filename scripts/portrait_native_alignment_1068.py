"""Blind native-grid finite-shutter hypotheses for paired development trials."""
import cv2
import numpy as np

from portrait_line_motion_1064 import estimate
from portrait_supported_crop import supported_crop


def shutter(vector, skew):
    """Integrate bilinear point footprints with a linear exposure ramp."""
    v = np.asarray(vector, dtype=float)
    if v.shape != (2,) or not np.isfinite(v).all() or not abs(skew) <= 1:
        raise ValueError("expected finite motion and skew in [-1,1]")
    if np.linalg.norm(v) > 80:
        raise ValueError("excessive motion")
    r = int(np.ceil(np.abs(v).max()/2))+1
    kernel = np.zeros((2*r+1, 2*r+1), dtype='f')
    for t in (np.arange(64)+.5)/64-.5:
        x, y = r+t*v
        a, b = int(x), int(y)
        kernel[b:b+2, a:a+2] += np.outer([1-y+b, y-b], [1-x+a, x-a])*(1+2*t*skew)
    return kernel/kernel.sum()


def restore(y, kernel):
    # Project iterative residuals into a bounded neighbourhood of the input.
    def apply(x, k):
        return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT_101)

    x = y.copy()
    for _ in range(10):
        delta = apply(y-apply(x, kernel), kernel[::-1, ::-1])
        x += delta + .08*cv2.Laplacian(x, -1)
        x = np.clip(x, y-36, y+36)
    return x-y


def candidates(frame, affine):
    raw, valid = supported_crop(frame, affine)
    mat = np.array(affine, dtype=float)
    vectors = [np.linalg.solve(mat[:, :2], m[:2]) for m in estimate(raw)]
    if max(map(np.linalg.norm, vectors)) > 80:
        return np.stack([raw])
    y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype('f')

    def warp(x):
        return cv2.warpAffine(x, mat, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    base = warp(frame.astype('f'))
    base[valid < 1] = raw[valid < 1]
    mix = np.clip((np.arange(512, dtype='f')[:, None]-255)/80, 0., 1.)
    out = [raw, base]
    for skew in (0., -.85, .85):
        a, b = [warp(restore(y, shutter(v, skew))) for v in vectors]
        delta = (1-mix)*a+mix*b
        delta[valid < 1] = 0
        out.append(base+delta[..., None])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
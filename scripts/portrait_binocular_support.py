"""Protect eye contours when a change occurs in only one transformed view."""
import cv2
import numpy as np

import portrait_joint_heads as joint


# Work on the aligned binocular strip. The margins allow a smooth transition.
STRIP = np.s_[168:312, 112:400]


def _blur(image, sigma, gpu):
    src = cv2.UMat(image) if gpu else image
    out = cv2.GaussianBlur(src, (0, 0), sigma)
    return out.get() if gpu else out


def _agreement(pictures, gpu):
    """Local normalized correlations, treating each pair of passes as one vote."""
    if gpu and not cv2.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable")
    gray = np.stack([cv2.cvtColor(pic[STRIP], cv2.COLOR_BGR2GRAY)
                     for pic in pictures], axis=2).astype(np.float32)
    band = _blur(gray, 1.4, gpu)-_blur(gray, 7., gpu)
    rms = np.sqrt(_blur(band*band, 7., gpu)+9.)
    for j in range(1, 9):
        same = (j-1)//2
        corr = _blur(band*band[..., j:j+1], 7., gpu)/(rms*rms[..., j:j+1])
        other = [np.maximum(corr[..., 2*i+1], corr[..., 2*i+2]) for i in range(4) if i != same]
        # Two independent view pairs must support any departure from the anchor.
        yield np.maximum(np.median(other, axis=0), corr[..., 0])


def _mask():
    y, x = np.indices((144, 288), np.float32)
    radius = np.hypot((np.abs(x-144.)-63.)/61., (y-72.)/39.)
    return np.clip((1.20-radius)/.44, 0., 1.)


def render(raw, center, variants, *, gpu=False):
    """Use only already projected predictions of a single aligned observation."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if len(variants) != 8:
        raise ValueError("Expected both passes in four views")
    pics = [center, *[p for p, _ in variants]]
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 or not camera.contains(raw, p)
           for p in pics) or any(not np.isfinite(e) or e < 0 for _, e in variants):
        raise ValueError("Expected valid projected views and nonnegative replay errors")
    mask = _mask()
    anchor = center[STRIP].astype(np.float32)
    for (pic, error), support in zip(variants, _agreement(pics, gpu)):
        weight = mask*np.clip((.80-support)/.48, 0., 1.)
        weight = _blur(weight, 3., gpu)[..., None]
        proposal = pic.copy()
        proposal[STRIP] = np.uint8(np.rint(pic[STRIP]+weight*(anchor-pic[STRIP])).clip(0, 255))
        # Do not replace the original generation error by its much smaller
        # post-blend value. Keep the cost of each new correction as well.
        drift = np.mean((np.float32(camera.forward(proposal))-raw)**2)
        yield camera.project_smooth(raw, proposal), float(np.sqrt(error**2+float(drift)))

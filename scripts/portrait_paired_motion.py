"""Limit local stretch and let paired features move together in the aligned face frame."""
import cv2
import numpy as np

import portrait_motion_families as family


def regularize(field, budget=.32):
    """Limit adjacent velocity changes, and damp asymmetric shifts without mirroring the face."""
    if (field.ndim != 3 or field.shape[-1] != 2 or min(field.shape[:2]) < 4
            or not np.isfinite(field).all() or not 0. < budget <= .5):
        raise ValueError("Expected a finite displacement field and a safe stretch limit")
    reflected = field[:, ::-1]*np.float32([-1., 1.])
    paired = .63*field+.37*reflected
    soft = cv2.GaussianBlur(np.float32(paired), (0, 0), 6.)
    # Bound the Frobenius norm of the forward differences over each cell.
    a, b = np.diff(soft, axis=0)[:, :-1], np.diff(soft, axis=1)[:-1]
    slope = float(np.sqrt(np.sum(a*a+b*b, axis=2)).max())
    return soft*min(1., budget/max(slope, 1.e-8))


def fields(raw, center, bank, *, gpu=False):
    parts = list(family.directions(raw, center, bank, gpu=gpu))
    for a, b in ((1., 1.), (-1., -1.), (1., -1.), (-1., 1.)):
        velocity = np.zeros((512, 512, 2), np.float32)
        for box, (mean, primary, secondary) in parts:
            t, u, l, r = box
            j = family.detail.REGIONS.index(box)
            s, z = ((a, b), (a*b, a), (b, a*b))[j]
            v = .72*mean + 2.45*(s*primary+z*secondary)
            velocity[t:u, l:r] += regularize(v)
        yield velocity


def render(raw, center, bank, *, gpu=False):
    camera = family.joint.BlockMeanCamera(512//family.joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Center must reproduce the observation")
    if gpu and not cv2.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable")
    for velocity in fields(raw, center, bank, gpu=gpu):
        modified = family.warp(center, velocity)
        error = float(np.mean((np.float32(camera.forward(modified))-raw)**2)**.5)
        yield camera.project_smooth(raw, modified), error

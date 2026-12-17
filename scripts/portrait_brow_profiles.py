"""Test coupled brow and eyelid variations on an aligned, exact camera input."""
import numpy as np

import portrait_joint_heads as joint
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats


def _protect(points, basis):
    """Taper brow movement above the upper eyelid in face coordinates."""
    fields, u, v = basis
    fields = fields.copy()
    _, _, down, scale = stats.frame(points)
    y, x = np.indices((256, 256), dtype=np.float32)*2+.5
    for first in (60, 68):
        eye = points[first:first+8]
        edge = (eye@down).min()
        ramp = np.clip(((edge-x*down[0]-y*down[1])/scale-2.)/16., 0., 1.)
        side = np.clip((60.-np.abs(x-eye[:, 0].mean())/scale)/20., 0., 1.)
        fields[1] *= 1.-side*(1.-ramp*ramp*(3.-2.*ramp))
    return fields, u, v


def variants(raw, image, infer, *, protect_eyes=True):
    """Return the first invertible displacement of each sign and its replay cost."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if image.shape != (512, 512, 3) or image.dtype != np.uint8 or not camera.contains(raw, image):
        raise ValueError("Expected an aligned candidate reproducing the observation")
    points = stats.locate(image, infer)
    basis = atlas._basis(points, stats.measurements(points))
    if protect_eyes:
        basis = _protect(points, basis)
    for sign in (-1., 1.):
        for step in (10., 8., 6., 4.):
            delta = np.array([0. if protect_eyes else sign*2., sign*step, 0., 0., 0., 0.])
            candidate = atlas._warp(image, basis, delta)
            if candidate is None:
                continue
            cost = float(np.mean((np.float32(camera.forward(candidate))-raw)**2)**.5)
            output = camera.project_smooth(raw, candidate)
            if not camera.contains(raw, output):
                raise ArithmeticError("Brow variation failed replay")
            yield output, cost, sign*step
            break

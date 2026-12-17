"""Sample six facial dimensions inside GFPGAN, conditioned on the current face."""
import cv2
import numpy as np

import portrait_brow_profiles as brows
import portrait_joint_heads as joint
import portrait_shape_atlas as atlas
import portrait_shape_statistics as geometry


# Orthogonal main effects at fixed budget. Interactions are not identifiable.
SIGNS = tuple((a, b, c, a*b, b*c, a*c) for a in (1, -1) for b in (1, -1) for c in (1, -1))


def changes(state):
    """Offsets in a frame in which the eye centers are 128 units apart."""
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Expected six finite facial measurements")
    eye, separation, nose, width, aperture, arc = state
    # Do not stretch a closed eyelid or closed lips to manufacture an interior.
    amplitudes = np.array([min(7., .49*max(0., eye)), min(11., .36*max(0., separation)),
                           min(10., .20*max(0., nose)), min(14., .16*max(0., width)),
                           min(13., .57*max(0., aperture)), 8.])
    return np.asarray(SIGNS)*amplitudes


def _sample_grid(delta):
    """Exponentiate a velocity in feature coordinates. Reject folding on both triangles."""
    if delta.shape != (128, 128, 2) or not np.isfinite(delta).all():
        raise ValueError("Invalid feature velocity")
    grid = np.indices((128, 128), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    for step in (1., .82, .64, .48, .32, .16, 0.):
        move = delta.astype(np.float32)*(-step/16.)
        for _ in range(4):
            move += cv2.remap(move, grid+move, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        coords = grid+move
        vertical, horizontal = np.diff(coords, axis=0), np.diff(coords, axis=1)

        def valid(a, b):
            det = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
            return det.min() >= .41 and det.max() <= 2.45

        if (valid(horizontal[:-1], vertical[:, :-1]) and valid(horizontal[1:], vertical[:, 1:])
                and coords.min() >= 0. and coords.max() <= 127.):
            return (coords[None]+.5)/64.-1., step
    raise ArithmeticError("Invalid sampling grid")


def grids(points):
    state = geometry.measurements(points)
    fields, u, v = brows._protect(points, atlas._basis(points, state))
    # The decoder has one spatial sample per 4 output pixels at this stage.
    fields = np.stack([cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA) for f in fields])
    for change in np.float32(changes(state)):
        dx = change[2]*fields[2]+change[3]*fields[3]
        dy = change[0]*fields[0]+change[1]*fields[1]+change[4]*fields[4]+change[5]*fields[5]
        yield _sample_grid((dx[..., None]*u+dy[..., None]*v)/4.)


def render(raw, center, features, infer, decode, *, log=None):
    """Warp decoder features only. Preserve the RGB skip and recheck the camera."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Expected an aligned anchor reproducing the input")
    points = geometry.locate(center, infer)
    try:
        geometry.frame(points)
    except ValueError:
        return
    for grid, step in grids(points):
        pic = decode((*features, grid))
        if pic.shape != center.shape or pic.dtype != np.uint8:
            raise ValueError("Expected aligned decoder output")
        # Retain projected exterior. Keep the footprint smooth across region boundaries.
        y, x = np.indices((128, 128), dtype=np.float32)
        dist = np.linalg.norm((grid[0]+1.)*64.-.5-np.stack((x, y), axis=-1), axis=2)
        area = cv2.dilate(np.minimum(1., dist*8.), np.ones((9, 9), np.uint8))
        mask = cv2.resize(cv2.GaussianBlur(area, (0, 0), 2.), (512, 512))[..., None]
        mixed = np.uint8(np.rint(center+mask*(np.float32(pic)-center)))
        err = float(np.mean((np.float32(camera.forward(mixed))-raw)**2)**.5)
        replayed = camera.project_smooth(raw, mixed)
        if not camera.contains(raw, replayed):
            raise ArithmeticError("Failed exact replay")
        if log is not None:
            log.append(step)
        yield replayed, err

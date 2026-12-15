"""Sample correlated changes of visible facial contours from a single aligned crop."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_shape_statistics as statistics

# Relative importance of one pixel of displacement, in normalized face units.
SCALES = np.array([3., 5., 6., 10., 7., 6.])


def plans(anchor, samples, count=6):
    """Select joint shapes, never independent per-pixel or per-feature winners."""
    if (anchor.shape != (6,) or samples.ndim != 2 or samples.shape[1] != 6 or not len(samples)
            or not np.isfinite(samples).all() or not np.isfinite(anchor).all()
            or not isinstance(count, int) or not 1 <= count <= 12):
        raise ValueError("Expected finite shape samples and a budget of 1 to 12")
    # Preserve pose and expression when regression toward a typical face is
    # strong. A nearly closed eyelid or mouth cannot be opened by stretching.
    maximum = np.array([min(7., max(anchor[0], 0.)*.50), 8., 10., 16.,
                        min(12., max(anchor[4], 0.)*.5), 9.])
    center = np.median(samples, axis=0)
    shift = np.clip(center-anchor, -maximum*.72, maximum*.72)
    goals = np.vstack((samples-anchor, samples-center))
    changes = np.clip(np.vstack((samples-center+shift, samples-center, shift)), -maximum, maximum)
    changes = np.unique(np.round(changes, 2), axis=0)
    diff = (changes[:, None]-goals[None])/SCALES
    errors = np.sqrt(np.mean(diff*diff, axis=2))
    current = np.sqrt(np.mean((goals/SCALES)**2, axis=1))
    allowed = np.linalg.norm(changes/SCALES, axis=1) >= 1.25
    tail = max(1, len(goals)//8)
    result = []
    for _ in range(count):
        if not allowed.any():
            break
        candidate = np.minimum(current, errors)
        cost = candidate.mean(axis=1)+np.partition(candidate, -tail, axis=1)[:, -tail:].mean(axis=1)
        cost[~allowed] = np.inf
        idx = int(np.argmin(cost))
        if np.all(candidate[idx] >= current):
            break
        current = candidate[idx]
        result.append(changes[idx])
        allowed &= np.linalg.norm((changes-changes[idx])/SCALES, axis=1) >= 1.55
    return result


def _basis(points, state):
    # Velocities are expressed in the observed anatomical frame. A proposal
    # can stretch the existing eye opening but does not paste a new iris.
    eyes, u, v, scale = statistics.frame(points)
    y, x = np.indices((256, 256), dtype=np.float32)*2.+.5
    u, v = np.float32(u), np.float32(v)

    def local(c):
        a, b = (x-float(c[0]))/float(scale), (y-float(c[1]))/float(scale)
        return a*u[0]+b*u[1], a*v[0]+b*v[1]

    def taper(value, start, end):
        q = np.clip((end-np.abs(value))/(end-start), 0., 1.)
        return q*q*(3.-2.*q)

    fields = np.zeros((6, 256, 256), np.float32)
    for j, eye in enumerate(eyes):
        a, b = local(eye)
        half = max(5., state[0]*.56)
        fields[0] += .5*np.clip(b/half, -1., 1.)*taper(a, 16., 39.)*taper(b, half, half+19.)
        brow = points[33+9*j:42+9*j].mean(axis=0)
        a, b = local(brow)
        fields[1] -= taper(a, 20., 53.)*taper(b, 4., 24.)
    a, b = local(points[55:60].mean(axis=0)*.6+points[54]*.4)
    half = max(16., state[2]/2.)
    fields[2] = .5*np.clip(a/half, -1., 1.)*taper(a, half, half+28.)*taper(b, 15., 52.)
    a, b = local((points[90]+points[94])*.5)
    half = max(24., state[3]/2.)
    envelope = taper(a, half, half+32.)*taper(b, 18., 44.)
    fields[3] = .5*np.clip(a/half, -1., 1.)*envelope
    h = max(6., state[4]*.55)
    fields[4] = .5*np.clip(b/h, -1., 1.)*taper(a, .40*half, half)*taper(b, h, h+24.)
    fields[5] = (.32-np.minimum((a/half)**2, 1.))*envelope
    return fields, np.float32(scale)*u, np.float32(scale)*v


def _warp(image, basis, change):
    fields, u, v = basis
    weights = np.float32(change)
    dx = weights[2]*fields[2]+weights[3]*fields[3]
    dy = weights[0]*fields[0]+weights[1]*fields[1]+weights[4]*fields[4]+weights[5]*fields[5]
    # Invert the stationary velocity by exponentiating eight small backward
    # steps. Check for foldovers on the final, full-resolution sampling grid.
    offset = -(dx[..., None]*u+dy[..., None]*v)/16.
    grid = np.indices((256, 256), dtype=np.float32)[::-1].transpose(1, 2, 0)
    for _ in range(3):
        offset += cv2.remap(offset, grid+offset, None, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    move = 2.*cv2.resize(offset, (512, 512), interpolation=cv2.INTER_LINEAR)
    vertical, horizontal = np.diff(move, axis=0)[:, :-1], np.diff(move, axis=1)[:-1]
    det = (1.+horizontal[..., 0])*(1.+vertical[..., 1])-horizontal[..., 1]*vertical[..., 0]
    if det.min() < .42 or det.max() > 2.4:
        return None
    coords = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0)
    return cv2.remap(image, coords+move, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def variants(raw, image, points, model, *, count=6, exact=True):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8
            or (exact and not camera.contains(raw, image))):
        raise ValueError("Expected an aligned face consistent with the camera")
    state = statistics.measurements(points)
    samples = statistics.distribution(raw, model)
    basis = _basis(points, state)
    for change in plans(state, samples, count):
        proposal = _warp(image, basis, change)
        if proposal is None:
            continue
        error = float(np.sqrt(np.mean((np.float32(camera.forward(proposal))-raw)**2)))
        if exact:
            proposal = camera.project_smooth(raw, proposal)
            if not camera.contains(raw, proposal):
                raise ArithmeticError("Invalid projected observation")
        yield proposal, change, error

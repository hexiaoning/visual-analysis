"""Research candidates for a single aligned exposure with four predicted phases."""
import numpy as np

from portrait_screen_hypotheses import _check, blur
from portrait_shutter_detail import different


def opposing_views(raw, phases):
    """Yield symmetric pairs. Exact replay here means a two-frame arithmetic mean."""
    _check(raw)
    if len(phases) != 4:
        raise ValueError("Expected four ordered predictions")
    for frame in phases:
        _check(frame)
    a, b, c, d = np.stack(phases).astype(np.float32)
    # Odd component of the least-squares line at times -3, -1, 1, 3.
    motion = (3*(a-d)+b-c)*.15
    signal = motion+.45*(motion-blur(motion, 2.))
    center = raw.astype(np.int32)
    limit = np.minimum(center, 255-center)
    for scale in (1., 1.4):
        offset = np.clip(np.rint(scale*signal).astype(np.int32), -limit, limit)
        yield (center+offset).astype(np.uint8), (center-offset).astype(np.uint8)


def propose(raw, phases, selected):
    """Only replace a singleton. Callers must still evaluate source fit and clarity."""
    if len(selected) != 1:
        return selected
    for first, second in opposing_views(raw, phases):
        if different(first, second) and different(second, first):
            return [first, second]
    return selected


def curved_exposure(raw, phases):
    """Research triplet with a 1:2:1 exposure, returned in time order."""
    _check(raw)
    if len(phases) != 4:
        raise ValueError("Expected four ordered predictions")
    for frame in phases:
        _check(frame)
    a, b, c, d = np.stack(phases).astype(np.float32)
    center = (a+d+2*(b+c))/6.
    velocity = (3*(a-d)+b-c)*.15
    curvature = (a+d-b-c)/3.
    observed = raw.astype(np.float32)
    residual = center-observed
    common = residual-blur(residual, 4.)+.27*(observed-blur(observed, 1.7))
    motion = velocity+.35*(velocity-blur(velocity, 2.))

    # Clamp the shared deviation before computing the room for odd motion.
    # Independent clipping of the three frames would break the replay.
    x = raw.astype(np.int32)
    room = np.minimum(x, 255-x)
    even = np.clip(np.rint(curvature+.55*common).astype(np.int32), -room, room)
    end = x+even
    limit = np.minimum(end, 255-end)
    odd = np.clip(np.rint(1.08*motion).astype(np.int32), -limit, limit)
    return tuple(frame.astype(np.uint8) for frame in (end+odd, x-even, end-odd))


def propose_curved(raw, phases, selected):
    """Try the curved trajectory for a singleton, then the two-frame model."""
    if len(selected) != 1:
        return selected
    first, _, last = curved_exposure(raw, phases)
    if different(first, last) and different(last, first):
        return [first, last]
    return propose(raw, phases, selected)

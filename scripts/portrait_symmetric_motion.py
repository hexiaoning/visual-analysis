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

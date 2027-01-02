"""Report face comparisons with missing support separated from actual mismatch."""
import cv2
import numpy as np
from portrait_pose_control_1012 import WINDOWS


def fractions(first, second):
    if first.shape != (512,512) or second.shape != first.shape:
        raise ValueError('invalid support geometry')
    if first.dtype != bool or second.dtype != bool:
        raise ValueError('expected descriptor validity masks')
    keep = cv2.erode((first & second).astype('uint8'), np.ones((5,5),'uint8'))
    return [float(keep[y:y+88,x:x+w].mean()) for x,y,w in WINDOWS]


def supported_check(record, support):
    """Keep source metrics. None means no defensible comparison in all four areas."""
    a = np.asarray(support, float)
    if a.shape != (4,) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError('invalid visible fractions')
    if a.min() < .5 or record['scores'] is None:
        return None
    # Existing symmetric two-sided gradient comparison with a regional veto.
    return bool(record['guarded'])


def tally(rows, indices):
    full = strict = missing = 0
    for row in rows:
        group = [row[j] for j in indices]
        hits = [t for t in group if t['supported'] is True]
        full += bool(hits)
        strict += any(all(t['local']) for t in hits)
        missing += bool(group) and all(t['supported'] is None for t in group)
    return [full,strict,missing]
"""Fit two different looks to one shutter while retaining common recovered detail."""
import cv2
import numpy as np

import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
from portrait_screen_hypotheses import _check, _bytes, blur


def sequence(raw, states):
    """Interpolate inner and outer time differences and their shared curvature."""
    _check(raw)
    if states.shape != (4, 192, 192) or not np.isfinite(states).all():
        raise ValueError('Expected four finite temporal estimates')
    y = shared.luminance(raw)
    source = raw.astype(np.float32)
    coarse = np.stack([cv2.resize(q, (512, 512), interpolation=cv2.INTER_CUBIC) for q in states])
    common = .5*(coarse[1]+coarse[2])
    mid = y+1.5*common
    bias = mid-y+.40*(y-blur(y, 1.25))
    inner = 1.8*(coarse[2]-common)
    outer = .90*(coarse[3]-coarse[0])
    curve = .60*(coarse[0]+coarse[3]-2.*common)

    def face(t):
        # Linear interpolation between the learned times and limited extrapolation.
        u = max(0., 1.5*t-.5)
        change = min(3.*t, 1.-u)*inner+u*outer
        center = bias+u*curve
        return [_bytes(source+np.clip(center+v*change, -85., 85.)[..., None]) for v in (-1., 1.)]

    return face


def separate(a, b):
    return detail.different(a, b) and detail.different(b, a)


def interval(raw, states):
    face = sequence(raw, states)
    lo = .333  # Fixed search grid used in calibration.
    hi = 1.45
    best = face(hi)
    if not separate(*best):
        return None
    for _ in range(5):
        t = .5*(lo+hi)
        ends = face(t)
        if separate(*ends):
            hi, best = t, ends
        else:
            lo = t
    path = [best[0], *face(hi/3.), best[1]]
    energy = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    info = [detail.assess(raw, path, j, path[j], energy) for j in (0, 3)]
    return hi, path, info


def target(rows):
    if not rows or rows[0][0] != 2 or any('projection' in m for _, _, m in rows):
        return False
    if len(rows) == 1:
        return True
    if len(rows) != 2:
        return False
    # Revisit generative endpoints and poorly supported extent estimates.
    # Preserve multi-transform consensus and other independently selected sets.
    j, _, record = rows[1]
    return j in (40, 43) or (j in (60, 63) and record['mean'] < .70)


def supported(t, info, single):
    if not 0. < t <= 1. or len(info) != 2:
        return False
    if single:
        limits = (.90, .82, .78, .86, .94)
    else:
        limits = (.85, .75, .70, .82, .92)
    fields = ('mean', 'min', 'mid', 'correlation', 'moving_mean')
    return all(m is not None and all(m[k] >= low for k, low in zip(fields, limits)) for m in info)


def revise(raw, rows, states):
    if not target(rows):
        return rows
    if len(rows) == 1:
        # Retain a single estimate on observations with substantial fine texture.
        if shared.band(raw, (.65, 2.2))[180:399, 134:376].std() >= 1.6:
            return rows
    found = interval(raw, states)
    if found is None:
        return rows
    t, path, info = found
    if not supported(t, info, len(rows) == 1):
        return rows
    exposure = _bytes(np.average(path, axis=0, weights=[1, 2, 2, 1]))
    return [(200+i, path[i], dict(m, condition='shutter-interval', spread_factor=t, exposure=exposure))
            for i, m in zip((0, 3), info)]


def expand(raw, rows, path, devices, *, cpu=False):
    from portrait_exposure_states import runner, states
    if not target(rows):
        return rows, devices

    def run(device):
        network, hw = runner(path, device)
        return revise(raw, rows, states(raw, network)), [devices, hw]

    if not cpu:
        try:
            return run('GPU')
        except RuntimeError:
            pass
    return run('CPU')

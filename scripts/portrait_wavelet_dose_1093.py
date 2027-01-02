"""Match predicted local detail power while keeping the candidate phase."""
import cv2
import numpy as np

from portrait_band_reliability_1075 import bands, features, pool


def split(y):
    low = [y]+[cv2.GaussianBlur(y, (0, 0), s) for s in (1., 2.5, 6.)]
    return [a-b for a, b in zip(low, low[1:])]


def request(raw, model):
    if model.shape != (25, 6) or not np.isfinite(model).all():
        raise ValueError("invalid detail calibration")
    obs = bands(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    log_power = features(obs)@model[:, ::2]
    return np.sqrt(np.maximum(0., np.exp(log_power.clip(-4, 7))-.04))


def adjust(y, target):
    """Local linearization of the three overlapping RMS measurements."""
    parts = split(y)
    response = [split(q) for q in parts]
    energy = np.stack([pool(q*q) for q in parts], -1)
    rms = np.sqrt(energy+.04)
    # d log(RMS_k) / d gain_j includes leakage between adjacent bands.
    jac = np.stack([np.stack([pool(q*r) for q, r in zip(parts, col)], -1)
                    for col in response], -1)/(energy[..., None]+.04)
    rhs = np.log((target+.2)/(rms+.2)).clip(-.50, .85)
    jt = jac.swapaxes(-1, -2)
    delta = np.linalg.solve(jt@jac+.045*np.eye(3), jt@rhs[..., None])[..., 0]
    result = np.zeros_like(y)
    for j, part in enumerate(parts):
        gain = delta[..., j].clip(-.5, (1.8, 1., .4)[j]).astype('f')
        result += part*cv2.resize(gain, (512, 512), interpolation=cv2.INTER_LINEAR)
    return result


def calibrate(raw, candidates, valid, model):
    if (candidates.shape != (9, 512, 512, 3) or candidates.dtype != np.uint8 or
            valid.shape != (512, 512) or not np.isfinite(valid).all()):
        raise ValueError("expected nine aligned candidates and a finite support mask")
    target = request(raw, model)
    v, u = np.indices(valid.shape, dtype='f')
    roi = np.clip(2.-((u-256)/161)**2-((v-292)/143)**2, 0., 1.)
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    mask = roi*np.clip((support-8.)/16., 0., 1.)
    out = [candidates[0]]
    for pic in candidates[1:]:
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        delta = adjust(y, target)
        delta += .6*adjust(y+delta, target)
        change = mask*delta.clip(-24., 24.)
        out.append(np.rint(pic+change[..., None]).clip(0, 255).astype('uint8'))
    return np.stack(out)
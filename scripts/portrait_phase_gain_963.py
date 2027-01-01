"""Calibrate registered temporal bands from short-exposure training pairs."""
import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint
from portrait_branches import measured_features
from portrait_directional_pair import hypotheses
from portrait_guided_phase import edge_strength
from portrait_motion_filter_955 import fit, _basis
from portrait_motion_inverse import structural_band, offset, translate
from portrait_retain_anchor import distinct_views


def bands(gray):
    levels = [gray.astype('f')]
    for sigma in (1.25, 3., 7., 16.):
        levels.append(cv2.GaussianBlur(levels[0], (0, 0), sigma))
    return np.stack([x-y for x, y in zip(levels, levels[1:])], 2)


def pool(x):
    return cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)


def log_rms(x):
    return .5*np.log(.16+pool(x*x))


def components(source, model):
    center, motion, error = restore_midpoint(source)
    raw = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    mid = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    axis, frames, trust, power = hypotheses(source, model)[0]
    views = []
    for index in (0, 3):
        residual = cv2.resize(frames[index], (512, 512), interpolation=cv2.INTER_CUBIC)
        q = np.rint(source.astype('f')+residual[..., None]).clip(0, 255).astype(np.uint8)
        shift = offset(structural_band(source), structural_band(q))
        views.append(translate(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype('f'), -np.array(shift)))
    delta = bands((views[1]-views[0])*.5)
    a, b = bands(raw), bands(mid)
    x, y, z = log_rms(a), log_rms(b), log_rms(delta)
    corr = pool(b*delta)*np.exp(-y-z)
    extra = np.broadcast_to(np.array([trust, np.sqrt(max(0., power)), np.linalg.norm(motion),
                                      error], 'f'), x.shape)
    v, u = np.mgrid[:32, :32].astype('f')
    location = np.stack([abs(u-15.5)/16., (v-17.5)/16.], 2)
    features = np.concatenate([x, y-x, z-y, np.abs(corr), extra, location], 2)
    features = np.concatenate([features, cv2.GaussianBlur(features, (0, 0), 1.5)], 2)
    return center, delta, z, features, error, axis


def example(source, refs, model):
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError("Four registered grayscale frames required")
    _, _, z, features, _, _ = components(source, model)
    truth = bands((refs[3].astype('f')-refs[0])*.5)
    label = log_rms(truth)-z
    return features[9:27, 7:25].reshape(324, -1), label[9:27, 7:25].reshape(324, 4)


def endpoints(center, delta, gain, strength):
    if not 0 <= strength <= 2 or not np.isfinite(gain).all():
        raise ValueError("Invalid band gain")
    scaled = cv2.resize(gain, (512, 512), interpolation=cv2.INTER_LINEAR)
    temporal = delta*np.exp(np.clip(scaled, -.7, 1.8))
    diff = np.rint(40.*np.tanh(strength*temporal.sum(2)/40.))
    radius = np.minimum(center, 255-center).min(2)
    step = np.clip(diff, -radius.astype('f'), radius)[..., None]
    return np.stack([center-step, center+step]).astype(np.uint8)


def candidates(source, model, calibration):
    center, delta, z, features, error, axis = components(source, model)
    gain = _basis(features, calibration)@calibration['beta']
    half = endpoints(center, delta, gain, .65)
    full = endpoints(center, delta, gain, 1.)
    pics = np.stack([source, center, *half, *full])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    sim = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    distinct = distinct_views(pics, source)
    ids = [1]
    for j in (4, 5, 2, 3):
        if (sim[j] >= .55 and .9*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, k) for k in ids)):
            ids.append(j)
    return pics, dict(ids=ids, fit=sim.tolist(), edge=sharp, rms=error, axis=axis,
                      gains=np.median(gain[9:27, 7:25], axis=(0, 1)).tolist())
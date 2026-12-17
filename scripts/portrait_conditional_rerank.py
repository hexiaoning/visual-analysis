"""Rank near-duplicate GFPGAN hypotheses using calibrated, single-view evidence."""
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_joint_heads as joint
import portrait_repeatable_motion as motion
import portrait_shape_statistics as geometry
from portrait_shape_atlas import SCALES


def measure(pic, infer):
    return geometry.measurements(geometry.locate(pic, infer))


def guide(raw, head, infer):
    preview = next(joint.candidates(raw, head))
    image = cv2.resize(preview, (512, 512), interpolation=cv2.INTER_CUBIC)
    return measure(image, infer)


def fit(previews, targets, count):
    """Calibrate preview bias, preserving correlated mistakes on held-out files."""
    x, y = [np.asarray(v, np.float64) for v in (previews, targets)]
    if (x.ndim != 2 or x.shape[1] != 6 or y.shape != x.shape
            or not isinstance(count, int) or not 32 <= count <= len(x)-16
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Need paired training and separate calibration measurements")
    origin = np.median(x[:count], axis=0)
    scale = np.maximum(x[:count].std(0), SCALES*.25)
    target = y[:count].mean(0)
    z = np.clip((x-origin)/scale, -3., 3.)
    a = z[:count]
    beta = np.linalg.solve(a.T@a + .06*count*np.eye(6), a.T@(y[:count]-target))
    errors = y[count:]-(target+z[count:]@beta)
    limits = np.quantile(y[:count], [.01, .99], axis=0)
    return dict(origin=origin, scale=scale, target=target, beta=beta,
                errors=errors, limits=limits)


def samples(preview, model):
    """These are empirical prediction errors, not identity probabilities."""
    x = np.asarray(preview, np.float64)
    n = len(model['errors'])
    shapes = dict(origin=(6,), scale=(6,), target=(6,), beta=(6, 6), errors=(n, 6), limits=(2, 6))
    if (x.shape != (6,) or not np.isfinite(x).all() or not 16 <= n <= 4096
            or any(model[k].shape != s or not np.isfinite(model[k]).all() for k, s in shapes.items())
            or np.any(model['scale'] <= 0) or np.any(model['limits'][0] > model['limits'][1])):
        raise ValueError("Invalid calibration")
    z = np.clip((x-model['origin'])/model['scale'], -3., 3.)
    mean = model['target']+z@model['beta']
    return np.clip(mean+model['errors'], *model['limits'])


def choose(loss, distinct, ids):
    """At maximum feasible size minimize nearest loss, then prefer the baseline."""
    loss = np.asarray(loss, dtype=np.float64)
    if (loss.ndim != 2 or not loss.size or not np.isfinite(loss).all()
            or not 1 <= len(ids) <= 9 or len(set(ids)) != len(ids)
            or min(ids) < 0 or max(ids) >= loss.shape[1]):
        raise ValueError("Invalid coverage table")
    allowed = {pair: distinct(*pair) for pair in combinations(ids, 2)}
    for size in range(len(ids), 0, -1):
        valid = [group for group in combinations(ids, size)
                 if all(allowed[pair] for pair in combinations(group, 2))]
        if valid:
            def key(group):
                best = np.min(loss[:, group], axis=1)
                return (best.mean()+.25*np.quantile(best, .9), 0 not in group, group)

            return min(valid, key=key)


def _detail(pic):
    small = cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA)
    return [area for band in joint.bands(small) for area in band]


def select(raw, head, pics, errors, infer, model):
    """Select from a single decoded set, without clear references or evaluation scores."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (not 1 <= len(pics) <= 9 or len(pics) != len(errors)
            or any(not np.isfinite(v) or v < 0. for v in errors)
            or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                   or not camera.contains(raw, p) for p in pics)):
        raise ValueError("Invalid hypothesis set")
    eligible = [i for i, e in enumerate(errors) if e**2 <= 2*errors[0]**2]
    different = patterns.supplement(pics, motion.signatures(pics))
    preview = next(joint.candidates(raw, head))
    try:
        x = measure(cv2.resize(preview, (512, 512), interpolation=cv2.INTER_CUBIC), infer)
    except ValueError:
        # Unreliable preview geometry cannot justify changing the anchor.
        return choose(np.zeros((1, len(pics))), different, eligible)
    draws = samples(x, model)
    fine = _detail(preview)
    loss = np.zeros((len(draws), len(pics)))
    usable = []
    for i in eligible:
        try:
            values = measure(pics[i], infer)
        except ValueError:
            continue
        # Penalize texture that contradicts the predicted local contours.
        mismatch = np.mean([joint._distance(a, b) for a, b in zip(fine, _detail(pics[i]))])
        loss[:, i] = np.sqrt(np.mean(((draws-values)/SCALES)**2, axis=1)) + mismatch
        usable.append(i)
    return choose(loss, different, usable) if usable else (0,)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, side, head, landmarks):
    with np.load(path, allow_pickle=False) as f:
        if (side not in (16, 32) or f['side'].item() != side
                or f['head'].item() != fingerprint(head)
                or f['landmarks'].item() != fingerprint(landmarks)):
            raise ValueError("Mismatched preview size or models")
        model = {k: f[k] for k in ('origin', 'scale', 'target', 'beta', 'errors', 'limits')}
    samples(model['origin'], model)
    return model

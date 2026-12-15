"""Predict a distribution of joint WFLW contours from a single block observation."""
from pathlib import Path
import hashlib

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_shape_statistics as stats


def _features(x):
    side = joint._side(x)
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if side == 16:
        y = cv2.resize(y, (32, 32), interpolation=cv2.INTER_CUBIC)
    features = []
    for patch in (y[8:19, 6:26], y[13:23, 10:22], y[18:28, 8:24]):
        bands = []
        for layer in (patch, patch-cv2.GaussianBlur(patch, (0, 0), 1.2)):
            z = layer.ravel()-layer.mean()
            bands.append(z/np.sqrt(z@z+16.*len(z)))
        features.append(np.concatenate(bands)/np.sqrt(2.))
    return np.concatenate(features)


def _kernels(x, ref):
    kernels = []
    for a, b in zip(np.split(x, (440, 680), 1), np.split(ref, (440, 680), 1)):
        dot = a@b.T
        d = (a*a).sum(1)[:, None]+(b*b).sum(1)-2.*dot
        kernels.append(.45*dot+.55*np.exp(-1.35*np.maximum(d, 0.)))
    shared = sum(kernels)/3.
    return [.38*shared+.62*k for k in kernels]


# Predict the two eyes together with their brows. Retain all cross-region
# correlations when sampling errors from the separate calibration fold.
PARTS = (np.r_[33:51, 60:76], np.r_[51:60], np.r_[76:96])
ORDER = np.argsort(np.concatenate(PARTS))


def _predict(features, model):
    if features.ndim != 2 or features.shape[1] != 1000:
        raise ValueError("Invalid observation features")
    pieces = [k@beta for k, beta in zip(_kernels(features, model['ref']),
                                        np.split(model['beta'], (68, 86), 1))]
    return np.concatenate(pieces, 1).reshape(-1, 63, 2)[:, ORDER]+model['center']


def fit(observations, points, n_train):
    n = len(observations)
    if len(points) != n or not 16 <= n_train <= n-8:
        raise ValueError("Independent fitting and calibration folds required")
    if len({joint._side(x) for x in observations}) != 1:
        raise ValueError("Mixed observation resolutions")
    for p in points:
        stats.frame(p)
    x = np.stack([_features(a) for a in observations])
    ref = x[:n_train]
    y = np.asarray(points, np.float64)
    center = np.mean(y[:n_train, 33:96], axis=0)
    beta = []
    for part, kernel in zip(PARTS, _kernels(ref, ref)):
        rhs = (y[:n_train, part]-center[part-33]).reshape(n_train, -1)
        beta.append(np.linalg.solve(kernel+.105*np.eye(n_train), rhs))
    model = dict(ref=ref, center=center, beta=np.concatenate(beta, 1),
                 side=joint._side(observations[0]))
    errors = y[n_train:, 33:96]-_predict(x[n_train:], model)
    correction = np.median(errors, axis=0)
    model['center'] += correction
    model['residuals'] = errors-correction
    return model


def load(path, side, landmarks):
    with np.load(Path(path), allow_pickle=False) as f:
        if (side not in (16, 32) or int(f['side']) != side or
                str(f['landmarks']) != hashlib.sha256(Path(landmarks).read_bytes()).hexdigest()):
            raise ValueError("Contour calibration mismatch")
        model = {key: f[key] for key in ('ref', 'beta', 'center', 'residuals', 'side')}
    n, m = len(model['ref']), len(model['residuals'])
    if (n < 16 or m < 8 or model['ref'].shape != (n, 1000) or model['beta'].shape != (n, 126)
            or model['center'].shape != (63, 2) or model['residuals'].shape != (m, 63, 2)
            or not all(np.isfinite(a).all() for a in model.values())):
        raise ValueError("Invalid contour coefficients")
    return model


def forecast(raw, model):
    if joint._side(raw) != int(model['side']):
        raise ValueError("Unexpected observation resolution")
    return _predict(_features(raw)[None], model)[0]

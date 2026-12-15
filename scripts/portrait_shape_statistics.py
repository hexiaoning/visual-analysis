"""Conditional ranges of eye, brow, nose and lip measurements for one block observation."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

import portrait_joint_heads as joint


def locate(image, infer):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR8 face")
    scale = .8
    transform = np.float32([[scale, 0, 127.5-256*scale], [0, scale, 127.5-306*scale]])
    frame = cv2.warpAffine(image, transform, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    blob = cv2.dnn.blobFromImage(frame, 1/127.5, (256, 256), (127.5,)*3)
    out = np.asarray(infer(blob), dtype=np.float32)
    if out.shape != (1, 98, 2) or not np.isfinite(out).all():
        raise ValueError("Invalid HR-noSA result")
    return cv2.transform((out+1)*127.5, cv2.invertAffineTransform(transform))[0]


def frame(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (98, 2) or not np.isfinite(p).all():
        raise ValueError("Expected 98 finite landmarks")
    centers = np.stack([p[60:68].mean(0), p[68:76].mean(0)])
    delta = centers[1]-centers[0]
    d = np.linalg.norm(delta)
    if (not 80. < d < 180. or delta[0] < .86*d or np.any(centers < 80.) or np.any(centers > 420.)
            or not 45. < np.linalg.norm(p[82]-p[76]) < 190.):
        raise ValueError("Unreliable landmark geometry")
    along = delta/d
    down = np.array([-along[1], along[0]])
    return centers, along, down, d/128.


def measurements(p):
    """Six measurements in units of 1/128 of the interocular distance."""
    eyes, u, v, scale = frame(p)
    x, y = p@u, p@v
    height = .5*sum((y[start+5:start+8]-y[start+1:start+4]).mean() for start in (60, 68))
    separation = (eyes@v).mean()-y[33:51].mean()
    aperture = (y[93:96]-y[89:92]).mean()
    arc = (y[90]+y[94]-y[76]-y[82])*.5
    return np.array([height, separation, x[59]-x[55], x[82]-x[76], aperture, arc])/scale


def _inputs(observations):
    views = []
    for raw in observations:
        side = joint._side(raw)
        g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if side == 16:
            g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_CUBIC)
        groups = []
        for crop in (g[9:19, 7:25], g[14:23, 10:22], g[19:28, 8:24]):
            def normalize(z):
                return ((z-z.mean())/np.sqrt(z.var()+16.)).ravel()/np.sqrt(z.size)
            high = crop-cv2.GaussianBlur(crop, (0, 0), 1.1)
            groups.extend([normalize(crop), normalize(high)])
        views.append(np.concatenate(groups))
    if not views:
        raise ValueError("Missing observations")
    return np.stack(views).astype(np.float64)/np.sqrt(6.)


def _similarity(left, right):
    dots = left@right.T
    d2 = (left**2).sum(1)[:, None]+(right**2).sum(1)-2.*dots
    return .55*dots+.45*np.exp(-1.7*np.maximum(0., d2))


def fit(observations, points, n_train):
    """Calibrate joint prediction errors on portraits excluded from regression."""
    n = len(observations)
    if len(points) != n or not 16 <= n_train <= n-8:
        raise ValueError("Separate regression and calibration portraits required")
    if len({joint._side(q) for q in observations}) != 1:
        raise ValueError("Use a single observation resolution")
    x = _inputs(observations)
    y = np.stack([measurements(p) for p in points])
    ref, truth = x[:n_train], y[:n_train]
    center = np.median(truth, axis=0)
    beta = np.linalg.solve(_similarity(ref, ref)+.18*np.eye(n_train), truth-center)
    forecast = center+_similarity(x[n_train:], ref)@beta
    errors = y[n_train:]-forecast
    bias = np.median(errors, axis=0)
    return dict(ref=ref, beta=beta, center=center+bias, residuals=errors-bias,
                limits=np.quantile(truth, [.01, .99], axis=0))


def distribution(raw, model):
    x = _inputs([raw])
    if model['ref'].ndim != 2 or model['ref'].shape[1] != x.shape[1]:
        raise ValueError("Incompatible appearance features")
    mean = model['center']+(_similarity(x, model['ref'])@model['beta'])[0]
    residual = model['residuals']
    bounds = model['limits']
    if (mean.shape != (6,) or residual.ndim != 2 or residual.shape[1] != 6 or len(residual) < 8
            or bounds.shape != (2, 6) or not all(np.isfinite(v).all() for v in (mean, residual, bounds))
            or (bounds[0] > bounds[1]).any()):
        raise ValueError("Invalid conditional shape statistics")
    return np.clip(mean+residual, *bounds)


def load(path, side, landmark_path):
    with np.load(Path(path), allow_pickle=False) as f:
        if side not in (16, 32) or int(f['side']) != side:
            raise ValueError("Unexpected block observation size")
        if str(f['landmarks']) != hashlib.sha256(Path(landmark_path).read_bytes()).hexdigest():
            raise ValueError("Geometry model mismatch")
        return {k: f[k] for k in ('ref', 'beta', 'center', 'residuals', 'limits')}

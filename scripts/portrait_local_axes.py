"""Infer an unsigned local displacement axis from an observed portrait."""
import cv2
import numpy as np

from portrait_ordered_inverse import _bands


def _pool(x, size):
    h, w = x.shape[:2]
    if not isinstance(size, int) or size < 1 or h % size or w % size:
        raise ValueError("Use a cell size dividing the image dimensions")
    return x.reshape(h//size, size, w//size, size, -1).mean(axis=(1, 3))


def orientation_features(raw, kernel, size=12):
    """Compare directional differences at three spacings in five signal bands."""
    center, bands = _bands(raw, kernel)
    features = []
    for index, image in enumerate((center, bands[0], bands[1], bands[3], bands[5])):
        x = image.mean(axis=2)
        if index == 0:
            x = x - cv2.GaussianBlur(x, (0, 0), 1.4)
        rms = np.sqrt(_pool(x*x, size) + .16)
        features.append(np.log(rms))
        for d in (1, 2, 3):
            p = np.pad(x, d, mode='reflect')
            diffs = []
            for dy, dx in ((0, d), (d, d), (d, 0), (d, -d)):
                y = p[d+dy:d+dy+x.shape[0], d+dx:d+dx+x.shape[1]]
                diffs.append((x-y)**2)
            energy = _pool(np.stack(diffs, axis=2), size)
            features.append(np.log(.16+energy) - 2*np.log(rms))
    return np.concatenate(features, axis=2).astype(np.float64)


def orientation_target(motion, size=12):
    """Double angles identify opposite displacements. Suppress very small motions."""
    motion = np.asarray(motion, dtype=np.float32)
    if not motion.size or motion.ndim != 3 or motion.shape[2] != 2 or not np.isfinite(motion).all():
        raise ValueError("Expected a finite xy displacement field")
    x, y = motion[..., 0], motion[..., 1]
    weight = 1. / (.09 + x*x + y*y)
    return _pool(np.stack(((x*x-y*y)*weight, 2*x*y*weight), axis=2), size).astype(float)


def fit_axes(pairs, ridge=.15):
    """Fit a two-component estimate on independent synthetic training observations."""
    pairs = list(pairs)
    if not pairs or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected training examples and positive regularization")
    for features, targets in pairs:
        if (features.ndim != 3 or not features.size or targets.shape != features.shape[:2]+(2,)
                or not np.isfinite(features).all() or not np.isfinite(targets).all()):
            raise ValueError("Expected matching grids of finite features and axes")
    x, y = map(np.vstack, zip(*pairs))
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1, 2)
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(.01)
    z = (x-mu)/sd
    w = np.linalg.solve(z.T @ z + ridge*len(x)*np.eye(z.shape[1]), z.T @ y)
    return mu, sd, w


def axis_field(feature, model):
    mu, sd, w = model
    return (feature-mu)/sd @ w


def axes_to_weights(field, shape, offset=0.):
    """Interpolate double angles and mix four axes, without choosing a motion sign."""
    h, w = shape
    if (field.ndim != 3 or not field.size or field.shape[2] != 2
            or not np.isfinite(field).all() or min(h, w) <= 0 or not np.isfinite(offset)):
        raise ValueError("Invalid grid or orientation offset")
    dense = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    theta = np.arange(4)*np.pi/2. - 2*offset
    logits = dense @ np.stack([np.cos(theta), np.sin(theta)])
    weights = np.exp(np.clip(8*logits, -12., 12.))
    return weights/weights.sum(axis=2, keepdims=True)


def mix_signed_pairs(pairs, field):
    """Combine eight direction pairs before quantization and independent camera replay."""
    values = np.asarray(pairs, dtype=np.float64)
    if (values.ndim != 5 or values.shape[:2] != (8, 2) or values.shape[-1] != 3
            or not values.size or not np.isfinite(values).all()):
        raise ValueError("Provide a midpoint and signed gap for each of eight directions")
    for quarter in range(4):
        weights = axes_to_weights(field, values.shape[2:4], quarter*np.pi/4.)
        for half in (0, 1):
            options = values[4*half:4*half+4]
            center = sum(weights[..., j, None]*options[j, 0] for j in range(4))
            delta = sum(weights[..., j, None]*options[j, 1] for j in range(4))
            for sign in (-1, 1):
                yield f'axis/{quarter}/{half}/{sign}', center+sign*delta

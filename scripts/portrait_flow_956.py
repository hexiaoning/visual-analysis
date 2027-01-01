"""Single-frame prediction of a spatially coherent short-exposure flow mode."""
import cv2
import numpy as np

from portrait_motion_filter_955 import example, fit, restore, features
from portrait_angular_953 import restore_midpoint


def descriptor(source):
    center, motion, _ = restore_midpoint(source)
    x = features(source, center)[0][8:28, 6:26, :19]
    stats = x.reshape(4, 5, 4, 5, -1).mean((1, 3))
    m = np.outer(motion, motion)
    return np.r_[stats.ravel(), m[np.triu_indices(4)]]


def trajectory(source, refs):
    """Backward maps from each aligned short exposure into its blurred input."""
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError("Four gray exposures required")
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    fields = []
    for frame in refs:
        flow = engine.calc(frame, gray, None)
        grid = cv2.resize(flow, (16, 16), interpolation=cv2.INTER_AREA)
        grid -= np.median(grid[5:13, 4:12], (0, 1))
        fields.append(np.clip(grid, -12, 12))
    fields = np.stack(fields)
    return (fields-fields.mean(0)).reshape(4, -1)


def mode(query, descriptors, trajectories):
    """Local second moment, invariant to reversing the order of the references."""
    if descriptors.ndim != 2 or trajectories.shape != (len(descriptors), 4, 512) or not len(descriptors):
        raise ValueError("Incompatible trajectory bank")
    z = (descriptors-query)/np.maximum(descriptors.std(0), .01)
    distance = (z[:, :-10]**2).mean(1)+.35*(z[:, -10:]**2).mean(1)
    ids = np.argsort(distance)[:12]
    weight = 1./(.1+distance[ids])
    weight /= weight.sum()
    a = (trajectories[ids]*np.sqrt(weight[:, None, None]/4)).reshape(-1, 512)
    roi = a.reshape(-1, 16, 16, 2)[:, 4:14, 3:13].reshape(len(a), -1)
    if not np.any(roi):
        return np.zeros((16, 16, 2), 'f')
    _, vectors = np.linalg.eigh(roi@roi.T)
    field = (vectors[:, -1]@a).reshape(16, 16, 2)
    if field.ravel()[np.argmax(np.abs(field))] < 0:
        field *= -1
    return np.clip(field*1.5, -8., 8.).astype('f')


def warp(pic, field):
    y, x = np.mgrid[:512, :512].astype('f')
    smooth = cv2.GaussianBlur(field, (3, 3), .7)
    flow = cv2.resize(smooth, (512, 512), interpolation=cv2.INTER_CUBIC)
    return cv2.remap(pic, np.stack([x, y], -1)+flow, None,
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def candidates(source, model):
    images, motion, rms = restore(source, model)
    field = mode(descriptor(source), model['descriptors'], model['trajectories'])
    base = images[3]
    return np.stack([source, images[1], warp(base, -field), base, warp(base, field)]), motion, rms
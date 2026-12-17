"""Choose a fixed number of distinct faces using paired shape and local appearance errors."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

import portrait_conditional_rerank as shape
import portrait_joint_heads as joint
from portrait_shape_atlas import SCALES


def patches(image):
    """Texture around both eyes, the nose and lips. Preserve contrast at two scales."""
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    rows = []
    for level in joint.bands(small):
        for area in level:
            z = cv2.resize(area, (10, 7), interpolation=cv2.INTER_AREA).astype(np.float64)
            z -= z.mean()
            rows.append(z.ravel()/np.sqrt(16.+np.mean(z**2)))
    return np.stack(rows)


def _predict(x, model):
    return model['offset']+(x[..., None, :]@model['beta']).squeeze(-2)


def fit(guides, targets, previews, originals, count):
    """Regularize towards predicted texture. Keep the calibration errors paired by photo."""
    geometry = shape.fit(guides, targets, count)
    x, y = (np.asarray(a, np.float64) for a in (previews, originals))
    if (x.shape != (len(guides), 8, 70) or x.shape != y.shape or len(x)-count > 4096
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected paired finite patches")
    a = x[:count]-x[:count].mean(0)
    b = y[:count]-y[:count].mean(0)
    t = a.transpose(1, 2, 0)
    reg = .75*count*np.eye(70)
    beta = np.linalg.solve(t@a.transpose(1, 0, 2)+reg, t@b.transpose(1, 0, 2)+reg)
    texture = dict(beta=beta, offset=y[:count].mean(0)-(x[:count].mean(0)[:, None]@beta)[:, 0])
    errors = y[count:]-_predict(x[count:], texture)
    texture['errors'] = errors
    texture['scale'] = np.sqrt(.025+np.mean(errors**2, axis=(0, 2)))
    return dict(geometry=geometry, texture=texture)


def draws(preview, position, model):
    geom = shape.samples(position, model['geometry'])
    tex = model['texture']
    return geom, _predict(patches(preview), tex)+tex['errors']


def distances(samples, images, positions, model):
    """A draw is covered only when one candidate matches its texture and geometry."""
    points, texture = samples
    g = (points[:, None]-np.asarray(positions)[None])/SCALES
    geometry = np.sqrt(np.mean(g**2, axis=2))
    vectors = np.stack([patches(pic) for pic in images])
    x = (texture[:, None]-vectors[None])/model['texture']['scale'][None, None, :, None]
    difference = np.sqrt(np.mean(x**2, axis=(2, 3)))
    return geometry, difference


def choose(loss, initial, ids, different, *, keep_center=False):
    """Rank equally sized distinct sets, optionally fixing the first candidate."""
    a = np.asarray(loss, np.float64)
    ids = tuple(ids)
    initial = tuple(initial)
    if (a.ndim != 2 or not a.size or not np.isfinite(a).all() or a.min() < 0
            or not 1 <= len(initial) <= len(ids) <= 17 or len(set(ids)) != len(ids)
            or len(set(initial)) != len(initial) or not set(initial).issubset(ids)
            or any(not isinstance(i, (int, np.integer)) or not 0 <= i < a.shape[1] for i in ids)):
        raise ValueError("Invalid selection table or initial set")

    if keep_center and initial[0] != 0:
        raise ValueError("Missing fixed baseline")

    @lru_cache(None)
    def allowed(i, j):
        return different(i, j)

    regret = a-a[:, ids].min(axis=1, keepdims=True)
    tail = max(1, len(a)//4)
    best = None
    for group in combinations(ids, len(initial)):
        if keep_center and 0 not in group:
            continue
        if not all(allowed(i, j) for i, j in combinations(group, 2)):
            continue
        if keep_center:
            # The center already protects the default face. Score each extra
            # directly so it cannot hide a poor estimate behind that anchor.
            cost = a[:, group].mean()
        else:
            gap = regret[:, group].min(axis=1)
            cost = gap.mean()+.35*np.partition(gap, -tail)[-tail:].mean()
        key = cost, -len(set(group).intersection(initial)), group
        if best is None or key < best:
            best = key
    if best is None:
        raise ValueError("Original budget cannot meet the diversity constraint")
    return best[2]


def select(raw, head, images, errors, initial, different, infer, model, *, eligible=None, log=None,
           keep_center=False):
    """Keep the previous result if the preview or its selected faces cannot be measured."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (not 1 <= len(images) <= 17 or len(errors) != len(images)
            or any(not np.isfinite(e) or e < 0 for e in errors)
            or any(p.dtype != np.uint8 or p.shape != (512, 512, 3)
                   or not camera.contains(raw, p) for p in images)):
        raise ValueError("Expected compatible projections")
    valid = [j for j, e in enumerate(errors) if e**2 <= 2*errors[0]**2
             and (eligible is None or j in eligible)]
    if not initial or not set(initial).issubset(valid):
        raise ValueError("Unsupported original set")
    preview = next(joint.candidates(raw, head))
    try:
        position = shape.measure(cv2.resize(preview, (512, 512), interpolation=cv2.INTER_CUBIC), infer)
    except ValueError:
        return tuple(initial)
    ids, values = [], []
    for j in valid:
        try:
            measurement = shape.measure(images[j], infer)
        except ValueError:
            if j in initial:
                return tuple(initial)
            continue
        ids.append(j)
        values.append(measurement)
    g, t = distances(draws(preview, position, model), [images[i] for i in ids], values, model)
    loss = np.zeros((len(g), len(images)))
    loss[:, ids] = g+2.*t
    if log is not None:
        log.update(ids=ids, geometry=g.mean(0).tolist(), texture=t.mean(0).tolist())
    return choose(loss, initial, ids, different, keep_center=keep_center)


def save(path, model, side, head, landmarks):
    arrays = {section+'_'+key: a for section, group in model.items() for key, a in group.items()}
    with open(path, 'xb') as f:
        np.savez(f, **arrays, side=side, head=shape.fingerprint(head), landmarks=shape.fingerprint(landmarks))


def load(path, side, head, landmarks):
    with np.load(path, allow_pickle=False) as f:
        if (side not in (16, 32) or f['side'].item() != side
                or f['head'].item() != shape.fingerprint(head)
                or f['landmarks'].item() != shape.fingerprint(landmarks)):
            raise ValueError("Calibration does not match the input size or models")
        geometry = {k: f['geometry_'+k] for k in ('origin', 'scale', 'target', 'beta', 'limits', 'errors')}
        dims = dict(beta=(8, 70, 70), offset=(8, 70), errors=(len(geometry['errors']), 8, 70), scale=(8,))
        texture = {k: f['texture_'+k] for k in dims}
    shape.samples(geometry['origin'], geometry)
    if (any(v.shape != dims[k] or not np.isfinite(v).all() for k, v in texture.items())
            or np.any(texture['scale'] <= 0)):
        raise ValueError("Invalid texture calibration")
    return dict(geometry=geometry, texture=texture)

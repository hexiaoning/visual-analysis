"""Infer joint facial displacement modes from training textures matched to a single observation."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_registered_detail as detail


def _plane(high):
    return np.uint8(np.clip(127.5 + 3.*cv2.GaussianBlur(high, (0, 0), 1.2), 0., 255.))


def _motion(first, second, gpu):
    if gpu:
        first, second = cv2.UMat(first), cv2.UMat(second)
    field = cv2.calcOpticalFlowFarneback(first, second, None, .5, 3, 21, 4, 5, 1.2, 0)
    return field.get() if gpu else field


def correspond(estimate, high, *, gpu=False):
    """Backward field in aligned pixels, discounted where the inverse fails."""
    a, b = _plane(estimate), _plane(high)
    y, x = np.indices(a.shape, dtype=np.float32)
    back = _motion(b, a, gpu)
    forward = _motion(a, b, gpu)
    inverse = cv2.remap(forward, x+back[..., 0], y+back[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    # Disoccluded texture should not pull a neighbouring edge over the opening.
    weight = 1./(1.+np.sum((back+inverse)**2, axis=2)/6.25)
    filt = lambda z: cv2.GaussianBlur(z, (0, 0), 4.5)
    return filt(back*weight[..., None])/(filt(weight)[..., None]+.12)


def axes(fields, costs, mask):
    """Weighted principal displacement fields using the small sample Gram matrix."""
    if (fields.ndim != 4 or fields.shape[1:] != (*mask.shape, 2) or len(fields) < 1
            or costs.shape != (len(fields),) or not np.isfinite(fields).all()
            or not np.isfinite(costs).all() or not np.isfinite(mask).all()):
        raise ValueError("Expected matching finite fields, costs and region mask")
    weights = np.exp(-np.minimum(40., (costs-costs.min())/.13))
    weights /= weights.sum()
    matrix = (fields*mask[None, ..., None]).reshape(len(fields), -1)
    mean = weights@matrix
    residual = (matrix-mean)*np.sqrt(weights[:, None])
    _, vectors = np.linalg.eigh(residual@residual.T)
    basis = vectors[:, -2:][:, ::-1].T@residual
    result = np.zeros((3, *fields.shape[1:]), np.float32)
    result[0] = mean.reshape(fields.shape[1:])
    for i, row in enumerate(basis, 1):
        # Fix arbitrary eigensolver sign before combining facial regions.
        if row[np.argmax(abs(row))] < 0:
            row = -row
        result[i] = row.reshape(fields.shape[1:])
    return result


def directions(raw, center, bank, *, gpu=False):
    pitch = 512//joint._side(raw)
    gray = detail._gray(center)
    high = gray-cv2.GaussianBlur(gray, (0, 0), pitch*.5)
    observation = detail._gray(raw)
    for box in detail.REGIONS:
        rows = bank.modes(observation, box, 10)
        if not rows:
            continue
        a, b, l, r = box
        local = high[a:b, l:r]
        fields = np.stack([correspond(local, v[3], gpu=gpu) for v in rows])
        yield box, axes(fields, np.asarray([v[0] for v in rows]), detail._window(box))


def warp(center, velocity):
    """Integrate the field with scaling and squaring before sampling the base once."""
    if velocity.shape != (512, 512, 2) or not np.isfinite(velocity).all():
        raise ValueError("Expected finite aligned velocity vectors")
    y, x = np.indices((512, 512), dtype=np.float32)
    grid = np.stack([x, y], 2)
    field = np.float32(velocity / np.sqrt(1.+np.sum(velocity**2, axis=2, keepdims=True)/144.) / 16.)
    for _ in range(4):
        field += cv2.remap(field, grid+field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(center, grid+field, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def render(raw, center, bank, *, gpu=False):
    """Explore opposite ends of the two axes. Never copy training colour or texture."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Center must reproduce the observation")
    if gpu and not cv2.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable")
    parts = list(directions(raw, center, bank, gpu=gpu))
    for a, b in ((1., 1.), (-1., -1.), (1., -1.), (-1., 1.)):
        velocity = np.zeros((512, 512, 2), np.float32)
        for j, ((t, u, l, r), (mean, primary, secondary)) in enumerate(parts):
            s, z = ((a, b), (a*b, a), (b, a*b))[j]
            velocity[t:u, l:r] += .72*mean + 2.45*(s*primary+z*secondary)
        modified = warp(center, velocity)
        error = float(np.mean((np.float32(camera.forward(modified))-raw)**2)**.5)
        yield camera.project_smooth(raw, modified), error

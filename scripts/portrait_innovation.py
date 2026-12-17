"""Predict local missing-detail responses and sample correlated fields from one observation."""
import cv2
import numpy as np

import portrait_generator_shapes as generator
import portrait_joint_heads as joint


def _cells(plane):
    return plane.reshape(32, 4, 32, 4).transpose(0, 2, 1, 3).reshape(32, 32, 16)


def _center(x):
    return x-x.mean(-1, keepdims=True)


def _features(gray):
    # Every prediction has the same phase relative to its 4x4 camera cell.
    p = np.pad(np.float32(gray), 4, mode='reflect')
    patches = np.lib.stride_tricks.sliding_window_view(p, (12, 12))[::4, ::4]
    contrast = np.sqrt(np.var(patches, axis=(2, 3))+64.)[..., None]
    # Retain the full center, with two-pixel samples in the surrounding ring.
    ring = patches.reshape(32, 32, 6, 2, 6, 2).mean((3, 5)).reshape(32, 32, 36)
    features = _center(np.concatenate([ring, _cells(gray)], axis=-1))/contrast
    return np.concatenate([features, np.ones_like(contrast)], axis=-1), contrast


def _observed(gray, truth):
    """Training only. Estimate signed phase and detail errors from the paired original."""
    gray = np.float32(gray)
    residue = _center(_cells(np.float32(truth)-gray))
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    dy, dx = np.gradient(cv2.GaussianBlur(gray, (0, 0), .65))
    basis = [_center(_cells(channel)) for channel in (dx, dy, gray-blur)]
    # Form correlation over a small neighborhood. Weak gradients carry little weight.
    def local(x):
        return cv2.GaussianBlur(np.mean(x, axis=-1), (3, 3), .72)

    norm = local(residue**2)+6.
    responses = np.stack([local(residue*b)/np.sqrt(norm*(local(b*b)+4.)) for b in basis], -1)
    return residue, responses


def _design(features, signed):
    return np.concatenate([features, *(features*signed[..., j:j+1] for j in range(3))], -1)


def fit(coarse, truth):
    """Pool regression statistics and a low-rank covariance. Store no training faces."""
    if (coarse.shape != truth.shape or coarse.ndim != 3 or coarse.shape[1:] != (128, 128)
            or len(coarse) < 64 or coarse.dtype != np.uint8 or truth.dtype != np.uint8):
        raise ValueError("Expected at least 64 aligned 128px training pairs")
    fields = []
    gram = np.zeros((212, 212), np.float64)
    cross = np.zeros((212, 16), np.float64)
    roi = np.s_[9:28, 6:26]
    for pic, original in zip(coarse, truth):
        # Mirror both members so the learned covariance respects left and right.
        for a, b in ((pic, original), (pic[:, ::-1], original[:, ::-1])):
            features, scale = _features(a)
            residual, signed = _observed(a, b)
            fields.append(signed[roi].ravel())
            x = _design(features[roi], signed[roi]).reshape(-1, 212)
            y = (residual[roi]/scale[roi]).reshape(-1, 16)
            gram += x.T@x
            cross += x.T@y
    ridge = len(fields)*.035
    weights = np.linalg.solve(gram+np.eye(212)*ridge, cross)
    samples = np.stack(fields)
    mean = samples.mean(0)
    samples -= mean
    values, vecs = np.linalg.eigh((samples.T@samples)/len(samples))
    if not values[-8] > 1.e-5:
        raise ValueError("Insufficient variation in training residuals")
    modes = vecs[:, -16:][:, ::-1].T.copy()
    modes *= np.sign(modes[np.arange(16), np.abs(modes).argmax(1)])[:, None]
    modes *= np.sqrt(np.maximum(values[-16:][::-1], 0.))[:, None]
    return np.float32(weights), mean.reshape(19, 20, 3), modes.reshape(16, 19, 20, 3)


def load(path):
    if str(path).lower().endswith('.onnx'):
        from portrait_edge_posterior import EdgeModel
        return EdgeModel(path)
    with np.load(path, allow_pickle=False) as z:
        if z['version'].item() != 1:
            raise ValueError("Unknown innovation model")
        model = z['weights'], z['mean'], z['modes']
    for a, shape in zip(model, [(212, 16), (19, 20, 3), (16, 19, 20, 3)]):
        if (a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                or np.max(np.abs(a)) > 20.):
            raise ValueError("Invalid innovation model")
    return model


def fields(mean, modes):
    """Opposite directions share a face-wide pattern of correlated local changes."""
    yield mean
    # Balanced sign patterns across the sixteen learned components.
    idx = np.arange(16)
    for bit in (1, 2, 4, 8):
        signs = np.where((idx & bit) == 0, 1., -1.).astype(np.float32)
        delta = np.einsum('i,iyxc->yxc', signs, modes)
        for sign in (-1., 1.):
            yield np.clip(mean+sign*4.*delta, -.84, .84)


def guides(raw, predict, model):
    import portrait_edge_posterior as edge
    if isinstance(model, edge.EdgeModel):
        yield from edge.guides(raw, predict, model)
        return
    side = joint._side(raw)
    camera = joint.BlockMeanCamera(128//side)
    central = next(joint.candidates(raw, predict))
    features, scale = _features(cv2.cvtColor(central, cv2.COLOR_BGR2GRAY))
    roi = np.s_[9:28, 6:26]
    weights, mean, modes = model
    y, x = np.indices((76, 80), np.float32)
    taper = np.clip(np.minimum.reduce([x, 79-x, y, 75-y])/9., 0., 1.)
    for signed in fields(mean, modes):
        delta = _center(_design(features[roi], signed)@weights)*scale[roi]
        detail = delta.reshape(19, 20, 4, 4).transpose(0, 2, 1, 3).reshape(76, 80)
        pic = np.float32(central)
        pic[36:112, 24:104] += (taper*52.*np.tanh(detail/52.))[..., None]
        yield camera.project_smooth(raw, np.uint8(np.clip(np.rint(pic), 0, 255)))


def render(raw, predict, model, encode, decode):
    """Encode each hypothesis afresh, without warping a common generated face."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    grid = generator.grid((), (0., 0., 0.))
    for small in guides(raw, predict, model):
        preview = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = decode((*encode(preview), grid))
        if draft.shape != preview.shape or draft.dtype != np.uint8:
            raise ValueError("Expected 512px BGR8 generator output")
        error = float(np.mean((np.float32(camera.forward(draft))-raw)**2)**.5)
        picture = camera.project_smooth(raw, draft)
        if not camera.contains(raw, picture):
            raise ArithmeticError("Innovation failed exact replay")
        yield picture, error

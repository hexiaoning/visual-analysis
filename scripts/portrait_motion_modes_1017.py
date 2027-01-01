"""Estimate within-exposure deformation modes without a second test frame."""
import cv2
import numpy as np

from portrait_echo_1008 import band, fit
from portrait_retain_anchor import distinct_views


def displacement(refs):
    """Training only. Symmetrize long and short baseline flow about mid exposure."""
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError('Four aligned training frames required')
    small = [cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA) for a in refs]

    def flow(i, j):
        f = cv2.calcOpticalFlowFarneback(small[i], small[j], None, .5, 4, 31, 4, 7, 1.5, 0)
        return cv2.resize(f, (16, 16), interpolation=cv2.INTER_AREA)

    field = .5*(flow(0, 3)-flow(3, 0))*.75 + .375*(flow(1, 2)-flow(2, 1))
    field -= field[6:13, 4:12].mean((0, 1))
    return cv2.GaussianBlur(field, (5, 5), .8)


def modes(fields, count=8):
    a = np.asarray(fields, dtype='f')
    if a.shape[1:] != (16, 16, 2) or not np.isfinite(a).all() or not 1 <= count <= min(len(a), 512):
        raise ValueError('Invalid training fields')
    y, x = np.indices((16, 16), dtype='f')
    mask = np.exp(-.5*(((x-7.5)/4)**2+((y-8.5)/4)**2))
    weighted = (a*mask[..., None]).reshape(len(a), -1)
    u, s, _ = np.linalg.svd(weighted, full_matrices=False)
    basis = u[:, :count].T @ a.reshape(len(a), -1)
    return (basis/np.maximum(s[:count, None], 1.e-6)).reshape(-1, 16, 16, 2)


def grid(n):
    y, x = np.indices((n, n), dtype='f')
    return np.stack((x, y), axis=-1)


def deform(pic, delta):
    return cv2.remap(pic, grid(len(pic))+delta, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def choose(raw, pic, basis):
    """Select the symmetric smear that best explains the observation."""
    obs, pred = band(raw), band(pic)
    if basis.shape[1:] != (16, 16, 2) or not len(basis) or not np.isfinite(basis).all():
        raise ValueError('Invalid basis')
    def error(p):
        x = p[45:104, 32:96]
        y = obs[45:104, 32:96]
        return float(np.mean((x-y)**2))

    initial = best = error(pred)
    selected = None
    for k, b in enumerate(basis):
        scale = np.sqrt(np.mean(b[6:13, 4:12]**2))
        if scale < 1.e-5:
            continue
        for amp in (2., 4., 6.):
            move = b*(amp/scale)
            move *= np.minimum(1., 16./np.maximum(np.linalg.norm(move, axis=2), .01))[..., None]
            delta = cv2.resize(move, (128, 128), interpolation=cv2.INTER_LINEAR)/4.
            replay = .5*(deform(pred, delta)+deform(pred, -delta))
            value = error(replay)
            if value < best:
                best = value
                selected = (k, amp, move)
    if selected is None:
        return [pic], dict(gain=0.)
    k, amp, move = selected
    field = cv2.resize(move, (512, 512), interpolation=cv2.INTER_LINEAR)
    pics = [pic, deform(pic, field), deform(pic, -field)]
    return pics, dict(gain=1.-best/initial, mode=k, amplitude=amp)


def retain(raw, pics, detect):
    """Keep the center, then require each endpoint to pass all pair vetoes."""
    distinct = distinct_views(pics, raw)
    kept = [0]
    for j in range(1, len(pics)):
        if all(distinct(k, j) for k in kept):
            replay = fit(raw, pics[j])
            if min(replay['eye'], replay['train']) >= .55 and detect(pics[j]) >= .32:
                kept.append(j)
    return kept


def signature(raw):
    """Normalized directional sharpness on the blurred face alone."""
    a = band(raw)
    blocks = []
    for sigma in (.5, 2.5):
        z = cv2.GaussianBlur(a, (0, 0), sigma)
        dx, dy = (cv2.Sobel(z, -1, i, 1-i) for i in (1, 0))
        gram = np.stack((dx*dx, dy*dy, .5*(dx+dy)**2, .5*(dx-dy)**2), -1)
        blocks.append(cv2.resize(gram[40:112, 28:100], (4, 4), interpolation=cv2.INTER_AREA))
    ratio = np.log((blocks[0]+1.)/(blocks[1]+1.))
    return ratio.ravel()


def mode_scores(basis, fields):
    """Sign-invariant projections of training trajectories."""
    def normal(a):
        x = np.asarray(a)[:, 6:13, 4:12].reshape(len(a), -1)
        return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-6)
    return np.abs(normal(fields)@normal(basis).T)


def predict(raw, signatures, scores):
    """Kernel smoother with bandwidth set by the training neighborhood."""
    distances = np.mean((signatures-signature(raw))**2, axis=1)
    bandwidth = max(float(np.median(distances)), 1.e-6)
    weights = np.exp(-3.*distances/bandwidth)
    return (weights@scores)/max(float(weights.sum()), 1.e-8)


def motion_model(inputs, fields):
    basis = modes(fields)
    scores = mode_scores(basis, fields)
    strength = np.sqrt(np.mean(np.asarray(fields)[:, 6:13, 4:12]**2, axis=(1, 2, 3)))
    features = np.stack([signature(x) for x in inputs])
    if len(features) != len(scores):
        raise ValueError('Unpaired training data')
    return basis, features, np.column_stack((scores-scores.mean(0), strength))


def conditioned(raw, pic, model):
    basis, features, targets = model
    estimate = predict(raw, features, targets)
    k = int(estimate[:-1].argmax())
    amp = float(np.clip(estimate[-1], 0., 6.))
    field = basis[k]
    scale = np.sqrt(np.mean(field[6:13, 4:12]**2))
    if scale < 1.e-5 or amp < .5:
        return [pic], dict(mode=k, amplitude=0.)
    field = field*(amp/scale)
    field *= np.minimum(1., 16./np.maximum(np.linalg.norm(field, axis=2), .01))[..., None]
    delta = cv2.resize(field, (512, 512), interpolation=cv2.INTER_LINEAR)
    return [pic, deform(pic, delta), deform(pic, -delta)], dict(mode=k, amplitude=amp)

def hybrid(raw, pic, model):
    """Learn the axis from local anisotropy and fit its extent by reblurring."""
    basis, features, targets = model
    k = int(predict(raw, features, targets)[:-1].argmax())
    pics, record = choose(raw, pic, basis[k:k+1])
    return pics, dict(record, mode=k)
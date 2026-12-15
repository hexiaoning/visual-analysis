"""Sample coherent subpixel patterns conditioned on one observed face, offline."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_joint_heads as joint


def load(path):
    path = Path(path)
    info = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha']:
        raise ValueError("Conditional flow model and metadata do not match")
    return joint.runner(path), info['scale']


def _condition(raw):
    side = joint._side(raw)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    low = (gray-127.)/56.
    total = cv2.boxFilter(low, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    count = cv2.boxFilter(np.ones_like(low), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    y, x = (np.indices((side, side), dtype=np.float32)+.5)*(2./side)-1.
    return np.stack((low, 2.*(low-total/count), x, y, np.full_like(y, side/8.-3.)))


def integrate(raw, model, *, pairs=8, steps=12, seed=634):
    """Integrate both signs of the same noise. Estimate the endpoint on the last step."""
    if not isinstance(pairs, int) or not 1 <= pairs <= 32 or not isinstance(steps, int) or not 2 <= steps <= 64:
        raise ValueError("Expected 1..32 noise pairs and 2..64 integration steps")
    condition = _condition(raw)
    size = len(raw)
    velocity, scales = model
    scale = np.asarray(scales[str(size)], np.float32)
    if scale.shape != (15,) or not np.isfinite(scale).all() or np.any(scale <= 0.):
        raise ValueError("Expected 15 finite positive DCT scales")
    features = np.empty((pairs*2, 23, size, size), np.float32)
    features[:, 15:20] = condition

    def field(state, t):
        features[:, :15] = state
        features[:, 20:] = np.float32([2.*t-1., np.sin(np.pi*t), np.cos(np.pi*t)])[:, None, None]
        v = velocity(features)
        if v.shape != state.shape or not np.isfinite(v).all():
            raise ValueError("Invalid velocity field")
        return v

    noise = np.random.default_rng(seed).standard_normal((pairs, 15, size, size), dtype=np.float32)
    state = np.concatenate((noise, -noise))
    for k in range(steps):
        v = field(state, k/steps)
        if k == steps-1:
            state = state+v/steps
        else:
            w = field(state+v/steps, (k+1)/steps)
            state = state+(v+w)*(.5/steps)
    axis = np.arange(4, dtype=np.float64)
    d = np.cos((axis+.5)*axis[:, None]*np.pi/4.)/np.sqrt(2.)
    d[0] = .5
    inverse = np.kron(d, d)[1:].astype(np.float32)
    coeff = state.transpose(0, 2, 3, 1)*scale
    blocks = (coeff@inverse).reshape(2*pairs, size, size, 4, 4)
    return blocks.transpose(0, 1, 3, 2, 4).reshape(2*pairs, 4*size, 4*size)


def drafts(raw, model, **options):
    """Retain the observed chroma. Generate only the missing luminance detail."""
    residuals = integrate(raw, model, **options)
    camera = joint.BlockMeanCamera(128//len(raw))
    base = cv2.resize(np.float32(raw), (4*len(raw),)*2, interpolation=cv2.INTER_CUBIC)
    for residual in residuals:
        image = base+residual[..., None]
        if len(raw) == 16:
            image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_CUBIC)
        pic = np.uint8(np.rint(np.clip(image, 0., 255.)))
        yield camera.project_smooth(raw, pic)


def distances(pictures):
    # Compare changes of phase in both eyes, nose and mouth. A flat region
    # contributes little. Constant shifts of brightness cancel.
    vectors = []
    for p in pictures:
        parts = []
        for band in joint.bands(p):
            for field in band:
                centered = field-field.mean()
                parts.append(centered.ravel()/np.sqrt(np.sum(centered**2)+16.*field.size))
        vectors.append(np.concatenate(parts))
    x = np.stack(vectors).astype(np.float64)
    g = x@x.T
    d = np.diag(g)
    return np.sqrt(np.maximum(d[:, None]+d[None]-2.*g, 0.)/8.)


def choose(cost, count):
    """Cover the sampled population with actual draws and reduce tail distance."""
    n = len(cost)
    if (cost.shape != (n, n) or not np.isfinite(cost).all() or np.any(cost < 0.)
            or not isinstance(count, int) or not 1 <= count <= n):
        raise ValueError("Invalid distance matrix or budget")
    tail = max(1, n//5)

    def loss(indices):
        best = cost[:, indices].min(axis=1)
        return best.mean()+np.sort(best)[-tail:].mean()

    selected = []
    for _ in range(count):
        selected.append(min((j for j in range(n) if j not in selected),
                            key=lambda j: loss([*selected, j])))
    for _ in range(4):
        start = tuple(selected)
        for i in range(count):
            others = selected[:i]+selected[i+1:]
            candidate = min((j for j in range(n) if j not in others), key=lambda j: loss([*others, j]))
            if loss([*others, candidate])+1.e-8 < loss(selected):
                selected[i] = candidate
        if tuple(selected) == start:
            break
    return tuple(selected)


def render(raw, model, restore, count=4):
    previews = list(drafts(raw, model))
    selected = choose(distances(previews), count)
    camera = joint.BlockMeanCamera(512//len(raw))
    images, errors = [], []
    for k in selected:
        enlarged = cv2.resize(previews[k], (512, 512), interpolation=cv2.INTER_CUBIC)
        guess = restore(enlarged)
        residual = np.float32(camera.forward(guess))-raw
        errors.append(float(np.sqrt(np.mean(residual**2))))
        image = camera.project_smooth(raw, guess)
        if not camera.contains(raw, image):
            raise ArithmeticError("Failed to reproduce block means")
        images.append(image)
    return images, errors, selected

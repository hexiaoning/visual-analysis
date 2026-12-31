"""Learn complementary filters against four real exposures and uncertain registration."""
import cv2
import numpy as np
from portrait_local_transfer import REGIONS, masks


def statistics(gray, frames):
    """Compress each training example into gradient inner products."""
    if (gray.shape != (192, 192) or frames.shape != (4, 192, 192)
            or not np.isfinite(gray).all() or not np.isfinite(frames).all()):
        raise ValueError("Expected a finite 192px observation and four references")

    def gradients(pic):
        x = cv2.GaussianBlur(pic.astype('f'), (0, 0), .68)
        return np.stack([cv2.Sobel(x, -1, j, 1-j) for j in (0, 1)], axis=2)

    x = np.lib.stride_tricks.sliding_window_view(gradients(gray), (5, 5), axis=(0, 1))
    y = np.stack([gradients(p) for p in frames])
    gram, cross = [], []
    for u, v in REGIONS:
        patch = x[v-17:v+13, u-22:u+18].reshape(-1, 25).astype('d')
        scale = max(1.e-6, np.linalg.norm(patch[:, 12]))
        patch /= scale
        targets = np.stack([y[:, v-15+dy:v+15+dy, u-20+dx:u+20+dx]
                            for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
        targets = targets.reshape(36, -1).astype('d')
        targets /= np.maximum(1.e-6, np.linalg.norm(targets, axis=1, keepdims=True))
        gram.append(patch.T @ patch)
        cross.append((targets @ patch).reshape(4, 9, 25))
    return np.stack(gram), np.stack(cross)


def objective(weights, gram, cross, softness=.025):
    """Reward best proposal per frame after taking its worst reference shift."""
    if softness <= 0 or not np.isfinite(softness):
        raise ValueError("Invalid temperature")
    ax = gram @ weights
    norm = np.sqrt(np.maximum(0., np.sum(weights*ax, axis=2)) + 1.e-8)
    dot = (cross.reshape(*gram.shape[:2], 36, 25) @ weights)
    score = dot / norm[:, :, None, :]
    pooled = score.mean(1).reshape(len(gram), 4, 9, -1)

    def softmax(a, axis):
        p = np.exp(a-a.max(axis=axis, keepdims=True))
        return p / p.sum(axis=axis, keepdims=True)

    worst = softmax(-pooled/softness, 2)
    low = pooled.min(2)
    robust = low + softness*np.log(9*worst.max(2))
    best = softmax(robust/softness, 2)
    value = robust.max(2) - softness*np.log(best.max(2)*weights.shape[2])
    derivative = (worst*best[:, :, None, :]).reshape(len(gram), 1, 36, -1)
    a = cross.reshape(*gram.shape[:2], 36, 25).swapaxes(2, 3) @ derivative
    b = (derivative*score).sum(axis=2)
    grad = (a/norm[:, :, None, :] - ax*(b/norm**2)[:, :, None, :]).mean(0)/16
    return value.mean(), grad, low.max(2).mean()


def propose(raw, prior, weights):
    """Apply each learned response to one input. Prior only supplies fine texture."""
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, prior))
            or weights.ndim != 3 or weights.shape[:2] != (4, 25) or not weights.shape[2]
            or not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1.)):
        raise ValueError("Invalid crops or non-unit filter sums")
    x = cv2.resize(raw.astype('f'), (192, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    fields = masks()
    base = cv2.GaussianBlur(raw.astype('f'), (0, 0), 1.25)
    fine = prior.astype('f')-cv2.GaussianBlur(prior.astype('f'), (0, 0), 1.35)
    for mode in weights.transpose(2, 0, 1):
        delta = sum(field*(cv2.filter2D(gray, -1, w.reshape(5, 5))-gray)
                    for field, w in zip(fields, mode))
        change = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
        yield np.clip(np.rint(base+fine+change[..., None]), 0, 255).astype('uint8')

def screened(base, guide, penalty):
    """Fit the sharp image while protecting the base at low spatial frequencies.

    Solve min ||x-guide||² + penalty * ||G(x-base)||² by reflected DCT,
    with G the heat kernel of the unit grid at scale 1.6 pixels.
    """
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (base, guide))
            or not np.isfinite(penalty) or penalty < 0):
        raise ValueError("Expected 512px BGR8 images and finite nonnegative penalty")
    k = 4*np.sin(np.pi*np.arange(512)/1024)**2
    response = np.float32(1/(1 + penalty*np.exp(-1.6**2*(k[:, None]+k[None, :]))))
    diff = guide.astype('f') - base
    transfer = cv2.merge([cv2.idct(cv2.dct(layer)*response) for layer in cv2.split(diff)])
    return np.clip(np.rint(base+transfer), 0, 255).astype('uint8')

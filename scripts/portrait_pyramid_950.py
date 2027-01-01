"""Learn local conditional subpixel structure and correlated innovations from clear faces."""
import numpy as np


def _tiles(x, width):
    return np.lib.stride_tricks.sliding_window_view(x, (width, width), axis=(-2, -1))


def _contexts(codes):
    x = codes.astype('f')*8.+3.5
    patch = _tiles(np.pad(x, ((0, 0), (2, 2), (2, 2)), mode='reflect'), 6)
    p = patch.reshape(len(x), 15, 15, 36)
    scale = np.sqrt(p.var(-1, keepdims=True)+100.)
    return (p-p.mean(-1, keepdims=True))/scale, scale


def fit(images):
    if (images.ndim != 3 or images.shape[1:] != (64, 64) or len(images) < 48
            or not np.isfinite(images).all() or images.min() < 0 or images.max() > 255):
        raise ValueError("Expected at least 48 clear grayscale training faces")
    x = images.astype('f')
    low = x.reshape(-1, 16, 4, 16, 4).mean((2, 4))
    p, s = _contexts(np.floor(low/8.))
    detail = x-low.repeat(4, 1).repeat(4, 2)
    y = _tiles(detail, 8)[:, ::4, ::4].reshape(len(x), 15, 15, 64)
    return dict(context=p.transpose(1, 2, 0, 3).copy(),
                detail=(y/s).transpose(1, 2, 0, 3).copy())


def _balance(images, code):
    # Within each 4x4 tile, adjust the common offset before rounding.
    y = images.reshape(-1, 16, 4, 16, 4).transpose(0, 1, 3, 2, 4)
    target = code.astype('f')[None, :, :, None, None]*8.+3.5
    y = np.clip(y, -512., 512.)
    lo, hi = -768., 768.
    for _ in range(13):
        mid = (lo+hi)*.5
        small = np.clip(y+mid, 0., 255.).mean((3, 4), keepdims=True) < target
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    q = np.rint(y+hi).clip(0, 255).astype(np.uint8)
    return q.transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)


def propose(code, model, seed=950):
    """Fit a local ridge model, then sample opposite residuals using shared noise."""
    if code.shape != (16, 16) or code.dtype != np.uint8 or code.max() > 31:
        raise ValueError("Expected 16px, five-bit input")
    context, scale = _contexts(code[None])
    n = model['context'].shape[2]
    k = min(96, n)
    noise = np.random.default_rng(seed).standard_normal(n).astype('f')
    w = np.array([1, 3, 5, 7, 7, 5, 3, 1], 'f')
    window = np.outer(w, w)
    field = np.zeros((2, 64, 64), 'f')
    norm = np.zeros((64, 64), 'f')
    for r, c in np.ndindex(15, 15):
        x = model['context'][r, c]-context[0, r, c]
        distance = np.sum(x*x, 1)
        ids = np.argsort(distance, kind='stable')[:k]
        a = np.column_stack((np.ones(k, 'f'), x[ids]))
        y = model['detail'][r, c, ids]
        gram = a.T@a+np.eye(37, dtype='f')*6.
        gram[0, 0] = k
        beta = np.linalg.solve(gram, a.T@y)
        # Reuse the same innovation for a training face across adjacent patches.
        delta = noise[ids]@(y-a@beta)/np.sqrt(k)
        pair = np.stack([beta[0], delta]).reshape(2, 8, 8)
        i, j = 4*r, 4*c
        field[:, i:i+8, j:j+8] += pair*window*scale[0, r, c, 0]
        norm[i:i+8, j:j+8] += window
    mean, dev = field/norm
    return _balance(np.stack([mean, mean+dev, mean-dev]), code)


def restore_set(code, model, baseline, restore, seed=950):
    """Run deterministic callbacks on the input code and on three upsampled guides."""
    import cv2
    from portrait_shared_observation_942 import project
    from portrait_guided_phase import edge_strength
    from portrait_retain_anchor import distinct_views
    from portrait_branches import measured_features
    from portrait_texture_943 import transfer

    def byte(x):
        return np.rint(x).clip(0, 255).astype(np.uint8)

    def expand(x):
        return cv2.resize(x.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)

    guides = propose(code, model, seed)
    anchors = [restore(expand(q).clip(0, 255).astype(np.uint8)) for q in guides]
    outputs = [project(code, 32, a) for a in [baseline(code), *anchors]]
    for guide, anchor in zip(guides, anchors):
        guided = transfer(expand(guide), anchor)
        outputs.append(project(code, 32, byte(.55*guided+.45*anchor)))
    x = [cv2.cvtColor(q, cv2.COLOR_GRAY2BGR) for q in outputs]
    sharp = np.array([edge_strength(q) for q in x])
    z = measured_features(x, np.ones((512, 512), 'f'))
    fit = z@z.mean(0)
    ref = expand(code*8+3).clip(0, 255).astype(np.uint8)
    diff = distinct_views(x, cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR))
    keep = []
    for j in np.argsort(-fit*np.minimum(sharp, sharp[0]), kind='stable').tolist():
        if sharp[j] >= .8*sharp[0] and fit[j] >= .45 and all(diff(j, k) for k in keep):
            keep.append(j)
    return np.stack(outputs), keep, sharp, fit

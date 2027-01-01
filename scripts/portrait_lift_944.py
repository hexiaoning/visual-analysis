"""Single 16x16 monochrome observation to correlated 32x32 portrait hypotheses."""
import numpy as np


def _patches(x):
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (2, 2), (2, 2)), mode='reflect'), (5, 5), axis=(1, 2))
    flat = windows.reshape(len(x), 16, 16, 25)
    contrast = np.sqrt(flat.var(-1, keepdims=True)+144.)
    return (flat-x[..., None])/contrast, contrast


def _basis(p, matrix):
    z = np.clip(p, -4., 4.)
    return np.concatenate([z, np.maximum(z@matrix, 0.), np.ones_like(z[..., :1])], -1)


def _unpack(tiles):
    return tiles.reshape(-1, 16, 16, 2, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)


def fit(images):
    """Regress four subpixel offsets per location. Fit uncertainty on held-out residuals."""
    if (images.ndim != 3 or images.shape[1:] != (64, 64) or len(images) < 40
            or not np.isfinite(images).all() or images.min() < 0 or images.max() > 255):
        raise ValueError("Expected a batch of 64px grayscale intensities")
    rng = np.random.default_rng(944)
    matrix = rng.normal(0., .2, (25, 96)).astype('f')
    train_count = 2*(len(images)*3//4)
    y = np.stack([images, images[:, :, ::-1]], 1).reshape(-1, 32, 2, 32, 2).mean((2, 4))
    blocks = y.reshape(-1, 16, 2, 16, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 16, 4)
    x = np.floor(blocks.mean(-1)/8.)*8.+3.5
    p, scale = _patches(x)
    delta = (blocks-x[..., None])/scale
    coefficients = []
    residual = np.zeros_like(blocks[train_count:])
    for i in range(16):
        row = []
        for j in range(16):
            a = _basis(p[:, i, j], matrix)
            t = a[:train_count]
            w = np.linalg.solve(t.T@t+np.eye(t.shape[1])*.006*len(t),
                                t.T@delta[:train_count, i, j])
            row.append(w)
            residual[:, i, j] = delta[train_count:, i, j]-a[train_count:]@w
        coefficients.append(row)
    return dict(matrix=matrix, weights=np.array(coefficients, dtype='f'),
                contexts=p[train_count:, 5:14, 3:13], residual=residual)


def propose(code, model, axes=4):
    """Use conditional residual eigenvectors to vary the whole face coherently."""
    if (code.shape != (16, 16) or code.dtype != np.uint8 or code.max() > 31
            or type(axes) is not int or not 1 <= axes <= 8):
        raise ValueError("Need a 16x16 five-bit observation and 1..8 axes")
    x = code.astype('f')*8.+3.5
    p, scale = _patches(x[None])
    a = _basis(p[0], model['matrix'])
    offsets = np.einsum('ijk,ijkl->ijl', a, model['weights'])
    diff = model['contexts']-p[:, 5:14, 3:13]
    distance = np.mean(diff**2, (1, 2, 3))
    near = distance.argsort(kind='stable')[:64]
    residual = model['residual'][near]
    region = residual[:, 5:14, 3:13].reshape(len(near), -1)
    centered = region-region.mean(0)
    _, v = np.linalg.eigh(centered@centered.T)
    amplitudes = v[:, -axes:].T.reshape(axes, -1) @ (
        residual-residual.mean(0)).reshape(len(near), -1)
    # A two-standard-deviation excursion along one conditional axis at a time.
    modes = amplitudes.reshape(axes, 16, 16, 4)*(2./np.sqrt(len(near)-1))
    options = np.concatenate([offsets[None], offsets+modes, offsets-modes])
    tiles = x[..., None]+scale*options
    tiles = np.rint(tiles).clip(0, 255).astype(np.int32)
    target = code.astype(np.int32)*32+14
    for _ in range(4):
        gap = target-tiles.sum(-1)
        active = np.where(gap[..., None] > 0, tiles < 255, tiles > 0)
        count = np.maximum(1, active.sum(-1))
        step, extra = np.divmod(abs(gap), count)
        change = step[..., None]+(active.cumsum(-1) <= extra[..., None])
        tiles = np.clip(tiles+active*np.sign(gap[..., None])*change, 0, 255)
    if not np.all(tiles.sum(-1) == target):
        raise ArithmeticError("Failed to conserve the measured block mean")
    return _unpack(tiles).astype(np.uint8)


def synthesize(code, model, structure, restore):
    """Generate from one 5-bit image. Callbacks receive no file or reference metadata.

    structure accepts either a 16x16 or a 32x32 code and returns a 128px
    luminance guide. restore returns a 512px monochrome image from a 512px
    monochrome model input. The returned scores are not probabilities.
    """
    import cv2
    from portrait_branches import measured_features
    from portrait_guided_phase import edge_strength
    from portrait_retain_anchor import distinct_views
    from portrait_shared_observation_942 import project
    from portrait_texture_943 import transfer

    def byte(x):
        return np.rint(x).clip(0, 255).astype(np.uint8)

    def expand(x):
        return cv2.resize(x.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)

    def observe_again(x):
        return project(code, 32, byte(x))

    def band(x):
        return x-cv2.GaussianBlur(x, (0, 0), 5.)

    def rms(x):
        return np.sqrt(cv2.boxFilter(x*x, -1, (31, 31))+1.)

    lifted = propose(code, model)
    direct = expand(code.astype('f')*8.+3.5).clip(0, 255).astype(np.uint8)
    base = [observe_again(direct), observe_again(restore(direct))]
    anchors = [restore(expand(lifted[j]).clip(0, 255).astype(np.uint8))
               for j in (0, 4, 8)]
    views = base+[observe_again(x) for x in anchors]
    for j, x in enumerate([code, *lifted]):
        guide = expand(structure(x))
        if j == 0:
            anchor = base[1]
        elif j == 1:
            anchor = anchors[0]
        else:
            anchor = anchors[1 if j <= 5 else 2]
        q = transfer(guide, anchor)
        views.append(observe_again(q))
        if j:
            detail = band(q)
            gain = np.clip(rms(band(anchor.astype('f')))/rms(detail), 1., 2.2)
            views.append(observe_again(q+(gain-1.)*detail))

    bgr = [cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in views]
    sharp = np.array([edge_strength(x) for x in bgr])
    features = measured_features(bgr, np.ones((512, 512), 'f'))
    fit = features@features[6::2].mean(0)
    different = distinct_views(bgr, bgr[0])
    keep = select_views(fit, sharp, different)
    return np.stack(views), keep, sharp, fit


def select_views(fit, sharp, different):
    """Keep a qualified unperturbed prediction before deduplicating variants."""
    fit, sharp = np.asarray(fit), np.asarray(sharp)
    if (fit.shape != (24,) or sharp.shape != (24,)
            or not np.isfinite([fit, sharp]).all() or sharp.min() < 0):
        raise ValueError("Expected 24 finite measurements and nonnegative sharpness")
    if sharp[1] == 0:
        return []
    score = fit*np.minimum(sharp, sharp[1])
    order = sorted(range(1, 24), key=lambda j: (j != 2, -score[j]))
    keep = []
    for j in order:
        if j == 5 or sharp[j] < .8*sharp[1] or fit[j] < .45:
            continue
        if all(different(j, k) for k in keep):
            keep.append(j)
    return keep

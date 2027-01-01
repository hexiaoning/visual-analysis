"""Predict within-cell luminance structure from local thumbnail evidence."""
import cv2
import numpy as np


def design(obs):
    if obs.shape not in [(n,n,3) for n in (16,32,64)] or obs.dtype != np.uint8:
        raise ValueError("expected square 16/32/64 pixel BGR8")
    y = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY).astype('f')
    patches = np.lib.stride_tricks.sliding_window_view(np.pad(y, 2, mode='reflect'), (5,5))
    d = patches.reshape(-1,25) - y.reshape(-1,1)
    scale = np.sqrt(36 + (d*d).mean(1,keepdims=True))
    x = d / scale
    w = np.random.default_rng(1058).standard_normal((25,128), dtype=np.float32) / 5
    z = x @ w
    return np.column_stack((x, np.tanh(z), np.abs(z), np.ones(len(x),'f'))), scale, y


def fit(images, size):
    from portrait_preimage import BlockMeanCamera
    if size not in (16,32,64) or not len(images):
        raise ValueError("empty training split or unsupported size")
    cam = BlockMeanCamera(512//size)
    gram = rhs = 0
    for pic in images:
        if pic.shape != (512,512,3) or pic.dtype != np.uint8:
            raise ValueError("invalid training frame")
        x, scale, y = design(cam.forward(pic))
        target = cv2.resize(cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f'),
                            (size*8,)*2,interpolation=cv2.INTER_AREA)
        cells = target.reshape(size,8,size,8).transpose(0,2,1,3).reshape(-1,64)
        delta = (cells - y.reshape(-1,1)) / scale
        gram = gram + (x.T @ x).astype('d')
        rhs = rhs + (x.T @ delta).astype('d')
    ridge = .0002 * size**2 * len(images)
    return np.linalg.solve(gram + ridge*np.eye(len(gram)), rhs).astype('f')


def candidates(obs, base, weights):
    from portrait_preimage import BlockMeanCamera
    x, scale, y = design(obs)
    n = len(obs)
    cam = BlockMeanCamera(512//n)
    if base.shape != (512,512,3) or not cam.contains(obs, base):
        raise ValueError("inconsistent base")
    if weights.shape != (x.shape[1],64) or not np.isfinite(weights).all():
        raise ValueError("invalid cell model")
    residual = (x @ weights) * scale
    cells = y.reshape(-1,1) + residual - residual.mean(1,keepdims=True)
    field = cells.reshape(n,n,8,8).transpose(0,2,1,3).reshape(8*n,8*n)
    field = cv2.resize(field, (512,512), interpolation=cv2.INTER_CUBIC)
    delta = field - cv2.cvtColor(base,cv2.COLOR_BGR2GRAY).astype('f')
    yield base
    for radius in (.24, .08):
        shift = cv2.GaussianBlur(delta, (0,0), radius*cam.scale)
        draft = np.clip(np.rint(base+shift[...,None]),0,255).astype('uint8')
        yield cam.project_smooth(obs, draft)


def sharpened(obs, broad):
    """Restore contrast across coherent predicted edges at two spatial scales."""
    from portrait_preimage import BlockMeanCamera
    design(obs)
    cam = BlockMeanCamera(512//len(obs))
    if broad.shape != (512,512,3) or not cam.contains(obs, broad):
        raise ValueError("inconsistent prior")
    y = cv2.cvtColor(broad, cv2.COLOR_BGR2GRAY).astype('f')
    for sigma, strength in [(1.2, 1.4), (2.2, 1.8)]:
        lo = cv2.GaussianBlur(y,(0,0),sigma)
        band = y - lo
        delta = 22 * np.tanh(strength * band / 22)
        draft = np.clip(np.rint(broad+delta[...,None]),0,255).astype('uint8')
        yield cam.project_smooth(obs, draft)
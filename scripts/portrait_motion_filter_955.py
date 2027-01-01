"""Estimate multiscale contrast from locally aligned short-exposure examples."""
import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint


def _bands(y):
    buf = [y.astype('f')]
    for sigma in (1., 2.5, 6., 12.):
        buf.append(cv2.GaussianBlur(buf[0], (0, 0), sigma))
    return np.stack([a-b for a, b in zip(buf, buf[1:])], -1)


def _pool(x):
    return cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)


def _energy(p):
    return .5*np.log(_pool(p*p)+.0625)


def features(source, center):
    """Energy slope, sensor noise, directional gradients and inversion response."""
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (source, center)]
    raw, mid = _bands(a), _bands(b)
    x, y = _energy(raw), _energy(mid)
    values = [x, y-x, np.diff(x, axis=-1)]
    for r in (1., 3.):
        sm = cv2.GaussianBlur(a, (0, 0), r)
        u, v = [cv2.Sobel(sm, -1, j, 1-j, scale=.125) for j in (1, 0)]
        uu, vv, uv = _pool(u*u), _pool(v*v), _pool(u*v)
        denom = uu+vv+.25
        values.append(np.stack([np.log(denom), (uu-vv)/denom, 2*uv/denom], -1))
    chroma = source.astype('f')-a[..., None]
    noise = chroma-cv2.GaussianBlur(chroma, (0, 0), 1.)
    values.append(np.stack([_pool(a)/255., np.log(_pool((noise**2).mean(2))+.25)], -1))
    f = np.concatenate(values, axis=2)
    return np.concatenate([f, cv2.GaussianBlur(f, (0, 0), 1.4)], -1), mid


def example(source, refs):
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError("Four short-exposure gray frames required")
    center, _, _ = restore_midpoint(source)
    x, mid = features(source, center)
    label = np.median([_energy(_bands(q)) for q in refs], 0)-_energy(mid)
    return x[9:27, 7:25].reshape(324, -1), label[9:27, 7:25].reshape(324, 4)


def _basis(x, model):
    z = np.clip((x-model['mean'])/model['scale'], -4., 4.)
    return np.concatenate([np.ones_like(z[..., :1]), z,
                           np.maximum(z@model['matrix'], 0.)], -1)


def fit(x, y):
    if (x.ndim != 2 or y.shape != (len(x), 4) or len(x) < 32
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid examples")
    rng = np.random.default_rng(955)
    model = dict(mean=x.mean(0), scale=np.maximum(x.std(0), .015),
                 matrix=rng.normal(0., x.shape[1]**-.5, (x.shape[1], 128)).astype('f'))
    a = _basis(x, model).astype('d')
    w = np.ones(len(x))
    for _ in range(3):
        b = a.T*w
        beta = np.linalg.solve(b@a+np.eye(a.shape[1])*25., b@y)
        w = np.minimum(1., .35/np.maximum(.001, np.linalg.norm(y-a@beta, axis=1)))
    return dict(**model, beta=beta.astype('f'))


def restore(source, model):
    center, motion, error = restore_midpoint(source)
    x, mid = features(source, center)
    predicted = _basis(x, model)@model['beta']
    loggain = cv2.resize(predicted, (512, 512), interpolation=cv2.INTER_LINEAR)
    loggain = np.clip(loggain, -.55, 1.35)
    outputs = [source, center]
    for fraction in (.5, 1., 1.5):
        gain = np.exp(loggain*np.array([1., .85, .4, .1], 'f')*fraction)
        delta = ((gain-1.)*mid).sum(2)
        limited = 24.*np.tanh(delta/24.)
        result = center.astype('f')+limited[..., None]
        outputs.append(np.rint(result).clip(0, 255).astype(np.uint8))
    return np.stack(outputs), motion, error

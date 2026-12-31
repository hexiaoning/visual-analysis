"""Estimate a spatially varying blur path from one observation, then refine by replay."""
import cv2
import numpy as np


def smooth(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def edge_path(y):
    """Estimate the principal axis of a local directional edge-width tensor."""
    if y.shape != (256, 256) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Expected finite float32 luma at half resolution")
    def gradient(s):
        z = smooth(y, s)
        return [cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (1, 0)]
    x, v = gradient(1.)
    norm = np.hypot(x, v)
    # Compare gradients at the same edge normal. A step blurred with sigma b
    # has peak gradient proportional to 1/sqrt(b*b+s*s).
    a, b = gradient(4.)
    ratio = np.clip((x*a+v*b)/(.5+norm*norm), .25, .935)
    width = (16.*ratio**2-1.)/(1.-ratio**2)
    u = (x*x-v*v)/(.1+norm*norm)
    w = 2*x*v/(.1+norm*norm)
    # Estimate the anisotropic part by weighted least squares on double angles.
    weight = np.minimum(norm, 12.)**2
    def avg(f):
        return smooth(weight*f, 20.)/(smooth(weight, 20.)+1.e-4)
    m, n, t = avg(u), avg(w), avg(width)
    aa, ab, bb = avg(u*u)-m*m+.06, avg(u*w)-m*n, avg(w*w)-n*n+.06
    c, d = avg(width*u)-t*m, avg(width*w)-t*n
    det = aa*bb-ab*ab
    h, k = (bb*c-ab*d)/det, (aa*d-ab*c)/det
    anchor = np.arctan2(k[75:190, 60:196].sum(), h[75:190, 60:196].sum())*.5
    theta = np.arctan2(k, h)*.5
    span = np.minimum(30., np.sqrt(24.*np.hypot(h, k)))
    span *= np.tanh(4.*np.cos(theta-anchor))
    return smooth(np.stack([span*np.cos(theta), span*np.sin(theta)], 2), 6.)


def sample(image, grid):
    return cv2.remap(image, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def replay(image, grid, path):
    """Return seven-sample average and its two motion derivatives."""
    grad = np.stack([cv2.Sobel(image, -1, j, 1-j, scale=.125) for j in (1, 0)], 2)
    out, jac = image.copy(), np.zeros_like(grad)
    for t in (-.5, -1/3, -1/6, 1/6, 1/3, .5):
        p = grid+t*path
        out += sample(image, p)
        jac += t*sample(grad, p)
    return out/7., jac/7.


def fit(observed, initial, steps=12):
    """Alternate backprojection with damped local Gauss-Newton motion updates."""
    if (observed.shape != (256, 256) or initial.shape != (256, 256, 2)
            or not all(x.dtype == np.float32 and np.isfinite(x).all()
                       for x in (observed, initial)) or not 1 <= steps <= 50):
        raise ValueError("Invalid observation, initial motion, or iteration count")
    grid = np.indices(observed.shape, dtype='f')[::-1].transpose(1, 2, 0).copy()
    path, latent = initial.copy(), observed.copy()
    for i in range(steps):
        pred, jac = replay(latent, grid, path)
        err = observed-pred
        if i >= 3 and i % 2:
            u, v = cv2.split(jac)
            def pool(x):
                return smooth(x, 9.)
            a, b, c = pool(u*u)+.12, pool(u*v), pool(v*v)+.12
            d, e = pool(u*err), pool(v*err)
            change = np.stack([c*d-b*e, a*e-b*d], 2)/(a*c-b*b)[..., None]
            path += .55*np.clip(change, -1., 1.)+.04*(initial-path)
        else:
            update = sum(sample(err, grid-t*path) for t in (-.5, -.25, 0., .25, .5))/5.
            latent += 1.25*update
            latent -= .11*(latent-smooth(latent, .8))
            latent = observed+np.clip(latent-observed, -65., 65.)
    return latent, path


def render(raw, scale):
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or not 0. < scale <= 2.:
        raise ValueError("Expected BGR8 input and positive motion scale up to two")
    y = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f'), (256, 256),
                   interpolation=cv2.INTER_AREA)
    latent, path = fit(y, scale*edge_path(y))
    change = cv2.resize(latent-y, (512, 512), interpolation=cv2.INTER_CUBIC)
    image = np.clip(np.rint(raw+change[..., None]), 0, 255).astype('uint8')
    field = cv2.resize(path, (512, 512))*2.
    grid = np.indices((512, 512), dtype='f')[::-1].transpose(1, 2, 0)
    return [sample(image, grid+t*field) for t in (.5, 1/6, -1/6, -.5)], path
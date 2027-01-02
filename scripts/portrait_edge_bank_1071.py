"""Conditional normal profiles learned from real short/long exposure pairs."""
import cv2
import numpy as np


def blur(y, sigma):
    return cv2.GaussianBlur(y, (0, 0), sigma)


def profiles(y, v, u):
    """Sample from dark to bright, preserving subpixel edge position."""
    if y.shape != (512, 512) or y.dtype != np.float32:
        raise ValueError("expected 512px float32 grayscale")
    z = blur(y, 3.)
    dx, dy = [cv2.Sobel(z, -1, i, 1-i, scale=.125)[v, u] for i in (1, 0)]
    mag = np.sqrt(dx*dx+dy*dy+.04)
    taps = np.float32([-16, -10, -6, -4, -2, -1, 0, 1, 2, 4, 6, 10, 16])
    def sample(pic, x, b):
        # Map dimensions must each fit a signed short.
        args = [coord.astype('f')[:, None]+taps*(delta/mag)[:, None]
                for coord, delta in ((u, x), (v, b))]
        return np.vstack([cv2.remap(pic, a, c, cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
                          for a, c in zip(*(np.array_split(t, 1+len(t)//24000) for t in args))])
    line = sample(y, dx, dy)
    scale = np.sqrt(16+line.var(axis=1))[:, None]
    normal = (line-line[:, 6:7])/scale
    tangent = (sample(z, dy, -dx)-line[:, 6:7])/scale
    x = np.column_stack((normal, tangent[:, ::3], mag/scale[:, 0], np.ones_like(dx)))
    # Soft conditioning on whether the center falls before or after a transition.
    phase = np.tanh(.6*(normal[:, 3]+normal[:, 9]))
    return np.hstack((x, x*phase[:, None], x*abs(phase[:, None]))), scale


def train(pairs):
    """Fit mean and both signed edge-displacement regressors."""
    xx = xy = None
    for frames, valid in pairs:
        if frames.shape != (5, 512, 512) or valid.shape != (512, 512):
            raise ValueError("expected input and four registered references")
        y, *refs = frames.astype('f')
        mask = cv2.erode(valid.astype('f'), np.ones((41, 41), 'uint8'))
        v, u = np.mgrid[152:424:3, 100:412:3].reshape(2, -1)
        ok = mask[v, u] >= .999
        v, u = v[ok], u[ok]
        if not len(u):
            continue
        x, scale = profiles(y, v, u)
        # Suppress brightness drift, retain contour movement shared over a strip.
        delta = np.column_stack([((q-y)-blur(q-y, 9.))[v, u] for q in refs])/scale
        order = np.column_stack([blur(q-y, 2.)[v, u] for q in refs])
        halves = np.take_along_axis(delta, np.lexsort((delta, order), axis=1), axis=1)
        targets = np.column_stack((halves.mean(1), halves[:, :2].mean(1),
                                   halves[:, 2:].mean(1))).clip(-3, 3)
        if xx is None:
            xx = np.zeros((x.shape[1], x.shape[1]))
            xy = np.zeros((x.shape[1], 3))
        xx += x.T@x
        xy += x.T@targets
    if xx is None:
        raise ValueError("no supported training profiles")
    return np.linalg.solve(xx+.0004*xx.trace()/len(xx)*np.eye(len(xx)), xy).astype('f')


def apply(pic, bank):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    v, u = np.mgrid[0:512, 0:512].reshape(2, -1)
    x, scale = profiles(y, v, u)
    d = ((x@bank)*scale).reshape(512, 512, 3)
    center = d[:, :, 0]
    spread = np.maximum(0., .5*(d[:, :, 2]-d[:, :, 1]))
    spread *= np.minimum(1., (scale.reshape(y.shape)-4)/4)
    region = np.tanh((np.arange(512, dtype='f')[:, None]-300)/24)
    def adjust(change):
        z = 32*np.tanh(change/32)
        return np.rint(pic+z[..., None]).clip(0, 255).astype('uint8')
    return np.stack([adjust(center), adjust(1.8*center)]+[
        adjust(center+s*spread) for s in (-1., 1., region, -region)])
"""Single-frame local appearance regression along a spectral motion axis."""
import cv2
import numpy as np
from portrait_patch_motion import forward


def field(grid):
    if grid.shape != (9, 9, 3) or not np.isfinite(grid).all():
        raise ValueError("Expected 9x9 axis estimates")
    m = np.array([[40., 0., 63.5], [0., 40., 63.5]], 'f')
    u, v, length = cv2.split(cv2.warpAffine(grid.astype('f'), m, (448, 448),
                                            borderMode=cv2.BORDER_REPLICATE))
    angle = .5*np.arctan2(v, u)
    span = np.clip(length, 0., 40.)
    dx, dy = np.cos(angle), np.sin(angle)
    # One time convention across the face even if the half-angle wraps.
    anchor = .5*np.arctan2(v.sum(), u.sum())
    span *= np.sign(dx*np.cos(anchor)+dy*np.sin(anchor))
    return np.stack([dx*span, dy*span], -1)


def samples(gray, flow, y, x):
    if (gray.shape != (448, 448) or gray.dtype != np.uint8
            or flow.shape != (448, 448, 2) or y.shape != x.shape):
        raise ValueError("Invalid native luminance, motion or coordinates")
    dx, dy = np.moveaxis(flow[y, x], -1, 0)
    center = gray[y, x].astype('f')
    smooth = cv2.GaussianBlur(gray.astype('f'), (0, 0), 1.4)
    length = np.hypot(dx, dy)
    scale = np.maximum(length, 1.)
    ux, uy = dx/scale, dy/scale
    features = []
    for image, offsets in [(gray.astype('f'), (.1, .25, .5, .75, 1., 1.5)),
                           (smooth, (.25, .5, 1.))]:
        for t in offsets:
            for sign in (-1., 1.):
                xs = x.astype('f')+dx*(t*sign)
                ys = y.astype('f')+dy*(t*sign)
                val = cv2.remap(image, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                features.append(val.reshape(x.shape)-center)
    for i, j in [(1, 0), (-1, 0), (0, 2), (0, -2), (0, 5), (0, -5)]:
        xs = x.astype('f')+i*ux-j*uy
        ys = y.astype('f')+i*uy+j*ux
        val = cv2.remap(smooth, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        features.append(val.reshape(x.shape)-center)
    data = np.stack(features, -1)
    rms = np.sqrt(25.+np.mean(data**2, -1))
    return np.concatenate([data/rms[..., None], (length/16.)[..., None]], -1), rms


def estimate(gray, grid, weights):
    flow = field(grid)
    y, x = np.indices(gray.shape)
    a, rms = samples(gray, flow, y, x)
    b, _ = samples(gray, -flow, y, x)
    pred = (forward(a, weights)[2]+forward(b, weights)[2][..., ::-1])*.5
    avg = (pred[..., 0]+2*pred[..., 1]+2*pred[..., 2]+pred[..., 3])/6.
    return np.moveaxis((pred-avg[..., None])*rms[..., None], -1, 0)

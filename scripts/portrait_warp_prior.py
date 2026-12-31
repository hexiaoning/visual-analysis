"""Fit a smooth midpoint and velocity field to a single blurred observation."""
import cv2
import numpy as np


def _coords(n):
    return np.indices((n, n), dtype='f')[::-1].transpose(1, 2, 0).copy()


def _sample(src, xy):
    return cv2.remap(src, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def fit(raw, prior, motion):
    """Gauss-Newton steps with a robust local normal matrix and smooth updates."""
    v = np.asarray(motion, 'f')
    if (v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) > 128.01
            or any(im.shape != (512, 512, 3) or im.dtype != np.uint8 for im in (raw, prior))):
        raise ValueError("Expected 512px BGR8 images and finite motion")
    fields = np.zeros((64, 64, 4), 'f')
    fields[..., 2:] = v*.5
    origin = fields.copy()
    for n, window, steps in ((128, 17, 6), (256, 19, 6)):
        def plane(im):
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype('f')
            return cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA)
        src, target = plane(prior), plane(raw)
        gx = cv2.Sobel(src, -1, 1, 0, scale=.125)
        gy = cv2.Sobel(src, -1, 0, 1, scale=.125)
        signal = np.stack([src, gx, gy], -1)
        xy = _coords(n)
        ratio = n/512.
        def pool(z):
            return cv2.resize(cv2.blur(z, (window, window)), (64, 64),
                              interpolation=cv2.INTER_AREA)
        for _ in range(steps):
            offset = cv2.resize(fields, (n, n))*ratio
            center = xy+offset[..., :2]
            acc = np.zeros((n, n, 5), 'f')
            for t in np.linspace(-1., 1., 7, dtype='f'):
                val = _sample(signal, center+t*offset[..., 2:])
                acc[..., :3] += val
                acc[..., 3:] += t*val[..., 1:]
            acc /= 7.
            residual = target-acc[..., 0]
            residual -= .8*cv2.blur(residual, (window, window))
            w = 1./np.sqrt(1.+(residual/10.)**2)
            j = acc[..., 1:]
            a = np.stack([pool(j*w[..., None]*j[..., k:k+1]) for k in range(4)], -1)
            b = pool(j*(w*residual)[..., None])
            ridge = np.array([.65, .65, .25, .25], 'f')
            a += np.diag(ridge)
            b -= .18*ridge*(fields-origin)*ratio
            update = np.linalg.solve(a, b[..., None])[..., 0]/ratio
            fields += .7*np.clip(update, -4., 4.)
            fields = cv2.GaussianBlur(fields, (0, 0), .85)
    return fields


def render(prior, fields):
    """Four samples and the full seven-time replay of a single sharp texture."""
    if (prior.shape != (512, 512, 3) or prior.dtype != np.uint8 or
            fields.shape != (64, 64, 4) or not np.isfinite(fields).all()):
        raise ValueError("Invalid image or path field")
    offset = cv2.resize(fields.astype('f'), (512, 512))
    center = _coords(512)+offset[..., :2]
    frames = [_sample(prior, center+t*offset[..., 2:])
              for t in np.linspace(-1., 1., 7, dtype='f')]
    return frames[::2], np.mean(frames, axis=0, dtype=np.float32)


def refine(raw, prior, fields, strength):
    """Backproject replay errors through approximate inverse motion maps."""
    if (raw.shape != prior.shape or raw.dtype != np.uint8 or
            not np.isfinite(strength) or not 0. < strength <= 1.):
        raise ValueError("Invalid observation or strength")
    _, replay = render(prior, fields)
    offset = cv2.resize(fields.astype('f'), (512, 512))
    xy = _coords(512)
    inverse = []
    for t in np.linspace(-1., 1., 7, dtype='f'):
        flow = offset[..., :2]+t*offset[..., 2:]
        uv = xy-flow
        for _ in range(3):
            uv = xy-_sample(flow, uv)
        inverse.append(uv)
    source = prior.astype('f')
    current = prior
    for _ in range(3):
        delta = raw.astype('f')-replay
        residual = sum(_sample(delta, uv) for uv in inverse)/7.
        change = current.astype('f')-source+residual
        current = np.clip(np.rint(source+strength*change), 0., 255.).astype('uint8')
        _, replay = render(current, fields)
    return current

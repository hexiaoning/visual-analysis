"""Estimate an unsigned joint motion distribution from a single exposure."""
import cv2
import numpy as np

POINTS = ((192, 236), (320, 236), (256, 312), (256, 374))


def signature(gray):
    """Relative directional derivative energy across three spatial scales."""
    if gray.shape != (512, 512) or gray.dtype != np.uint8:
        raise ValueError("expected aligned gray8")
    bands = []
    for sigma in (1., 2.5, 5.):
        low = cv2.GaussianBlur(gray.astype('f'), (0, 0), sigma)
        dx, dy = [cv2.Sobel(low, -1, j, 1-j, scale=.125) for j in (1, 0)]
        block = []
        for x, y in POINTS:
            roi = np.s_[y-42:y+42, x-56:x+56]
            a, b = dx[roi], dy[roi]
            block.append([np.mean(z*z) for z in (a, b, (a+b)*.7071, (a-b)*.7071)])
        bands.append(np.log(np.array(block)+.01))
    return np.stack([bands[0]-bands[1], bands[1]-bands[2]]).ravel()


def example(frames):
    """Training only. Flow is measured after the dataset's global registration."""
    if frames.shape != (5, 512, 512) or frames.dtype != np.uint8:
        raise ValueError("expected exposure plus four ordered frames")
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = flow.calc(frames[1], frames[4], None)
    b = flow.calc(frames[4], frames[1], None)
    def median(f):
        return np.array([np.median(f[y-30:y+30, x-40:x+40], axis=(0, 1))
                         for x, y in POINTS])
    return np.r_[signature(frames[0]), ((median(a)-median(b))*.5).ravel()]


def modes(gray, bank):
    """Weighted second moment retains relative directions despite time reversal."""
    if bank.ndim != 2 or bank.shape[1] != 40 or len(bank) < 8 or not np.isfinite(bank).all():
        raise ValueError("invalid motion bank")
    keys, vectors = np.split(bank.astype('d'), [32], axis=1)
    z = (keys-signature(gray))/np.maximum(keys.std(0), .12)
    dist = np.mean(z*z, axis=1)
    w = np.exp(-(dist-dist.min())/.38)
    # Suppress common translation before learning differential facial motion.
    joint = vectors.reshape(-1, 4, 2)
    joint = joint-.75*joint.mean(1, keepdims=True)
    v = np.clip(joint.reshape(-1, 8), -24., 24.)
    cov = (v.T*w)@v/w.sum()
    d, u = np.linalg.eigh(cov)
    axes = (u[:, -2:]*np.sqrt(np.maximum(d[-2:], 0.))).T[::-1].reshape(2, 4, 2)
    return axes.astype('f')


def generate(raw, center, valid, bank):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            center.shape != raw.shape or center.dtype != np.uint8 or
            valid.shape != raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError("invalid supported image")
    axes = modes(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), bank)
    y, x = np.indices(valid.shape, dtype='f')
    kernels = np.stack([np.exp(-((x-u)**2+(y-v)**2)/(2*51.**2)) for u, v in POINTS])
    mask = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    alpha = np.minimum(1., mask/20.)*np.minimum(1., 2*kernels.sum(0))
    points = np.asarray(POINTS, dtype='f')
    gram = np.exp(-((points[:, None]-points[None])**2).sum(-1)/(2*51.**2))
    weights = np.einsum('ij,jhw->ihw', np.linalg.inv(gram+.02*np.eye(4, dtype='f')), kernels)
    result = [center]
    for axis in axes:
        field = np.einsum('ihw,ic->hwc', weights, axis)*alpha[..., None]
        for t in (-.5, -.167, .167, .5):
            moved = cv2.remap(center, x+t*field[..., 0], y+t*field[..., 1],
                              cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            result.append(moved)
    return np.stack(result), axes
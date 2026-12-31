"""Spatially varying motion inversion for a single aligned exposure."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix


def displacement(raw, states):
    """Estimate backwards sampling offsets into a common latent frame."""
    if (len(states) != 4 or any(im.shape != (512, 512, 3) or im.dtype != np.uint8
                               for im in (raw, *states))):
        raise ValueError("Expected one observation and four BGR8 predictions")
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    flows = []
    for im in states:
        target = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(target, gray, None, .5, 4, 39, 5, 7, 1.5, 0)
        flows.append(cv2.GaussianBlur(flow, (0, 0), 9.))
    a, b, c, d = np.stack(flows)
    return np.stack(flows)-(a+2*b+2*c+d)/6.


def shutter(paths):
    """Sparse bilinear exposure matrix, including its replicated borders."""
    if (paths.ndim != 4 or paths.shape[0] != 4 or paths.shape[-1] != 2
            or min(paths.shape[1:3]) < 2 or not np.isfinite(paths).all()):
        raise ValueError("Expected four finite H by W displacement fields")
    _, h, w, _ = paths.shape
    y, x = np.indices((h, w), dtype=np.float32)
    rows = np.arange(0, 4*(h*w+1), 4, dtype=np.int32)
    operator = None
    for field, weight in zip(paths, (1., 2., 2., 1.)):
        sx = np.clip(x+field[..., 0], 0., w-1.)
        sy = np.clip(y+field[..., 1], 0., h-1.)
        ix = np.minimum(sx.astype(np.int32), w-2)
        iy = np.minimum(sy.astype(np.int32), h-2)
        u, v = sx-ix, sy-iy
        base = iy*w+ix
        cols = np.stack([base, base+1, base+w, base+w+1], -1)
        weights = np.stack([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v], -1)
        step = csr_matrix(((weights*(weight/6.)).astype('f').ravel(),
                           cols.ravel(), rows), shape=(h*w, h*w))
        operator = step if operator is None else operator+step
    operator.eliminate_zeros()
    return operator


def recover(plane, paths, iterations=12, penalty=.06):
    """Damped least squares around the measured image with an exact adjoint."""
    if (plane.shape != paths.shape[1:3] or not np.isfinite(plane).all()
            or type(iterations) is not int or iterations < 1
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Invalid plane or regularization")
    a = shutter(paths)
    adj = a.T.tocsr()
    observed = plane.astype(np.float32).ravel()
    rhs = adj@(observed-a@observed)
    change = np.zeros_like(observed)
    direction = rhs.copy()
    energy = rhs@rhs
    stop = max(1.e-7, energy*1.e-8)
    for _ in range(iterations):
        if energy <= stop:
            break
        projected = adj@(a@direction)+penalty*direction
        alpha = energy/(direction@projected)
        change += alpha*direction
        rhs -= alpha*projected
        remaining = rhs@rhs
        direction = rhs+(remaining/energy)*direction
        energy = remaining
    return (observed+change).reshape(plane.shape)


def render(raw, paths, penalty=.06):
    """Render four poses from the same fitted luma and observed chroma."""
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8
            or paths.shape != (4, 512, 512, 2) or not np.isfinite(paths).all()):
        raise ValueError("Expected BGR8 and matching paths")
    src = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    latent = recover(src, paths, penalty=penalty)
    delta = np.clip(latent-src, -raw.min(2).astype('f'), 255.-raw.max(2))
    base = raw.astype('f')+delta[..., None]
    y, x = np.indices(src.shape, dtype='f')
    return [np.rint(cv2.remap(base, x+field[..., 0], y+field[..., 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)).astype('uint8')
            for field in paths.astype('f')]


def tracked_displacement(states):
    """Track between the outer predictions without using the blurred centre.

    Contrast normalization reduces the influence of exposure changes. Reject
    disagreement between directions using a smooth confidence weight and
    use the same linear path in reverse if the frames are reversed.
    """
    if (len(states) != 4 or any(im.shape != (512, 512, 3) or im.dtype != np.uint8
                                for im in states)):
        raise ValueError("Expected four BGR8 predictions")

    def normalized(p):
        g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        band = g-cv2.GaussianBlur(g, (0, 0), 12.)
        rms = np.sqrt(4.+cv2.GaussianBlur(band*band, (0, 0), 12.))
        return np.clip(128.+48.*band/rms, 0., 255.).astype('uint8')

    def track(a, b):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(1)
        return dis.calc(a, b, None)

    a, b = normalized(states[0]), normalized(states[3])
    fwd, back = track(a, b), track(b, a)
    confidence = 1./(1.+np.sum((fwd+back)**2, axis=2)/16.)
    denom = cv2.GaussianBlur(confidence, (0, 0), 13.)
    motion = cv2.GaussianBlur((fwd-back)*confidence[..., None], (0, 0), 13.)
    motion /= 2.*np.maximum(denom, .15)[..., None]
    motion = np.clip(motion, -30., 30.)
    return np.stack([motion*t for t in (.5, 1./6., -1./6., -.5)])

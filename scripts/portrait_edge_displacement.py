"""Local regressions for a mean view and two opposite edge motions per axis."""
import cv2
import numpy as np


def gradients(y):
    s = cv2.GaussianBlur(y, (0, 0), 1.4)
    return [cv2.Sobel(s, -1, a, 1-a, scale=.125) for a in (1, 0)]


def bins(y):
    gx, gy = gradients(y)
    a, b, c = [cv2.blur(z, (13, 13)) for z in (gx*gx, gy*gy, gx*gy)]
    angle = np.arctan2(2*c, a-b)
    direction = np.rint(angle*(4./np.pi)).astype('i') % 8
    strength = np.digitize(a+b, (4., 30.))
    coherence = np.sqrt((a-b)**2+4*c*c)/(a+b+.1)
    return (direction*3+strength)*2+(coherence > .55)


def targets(x):
    """Select whole-frame values by neighborhood displacement, never by brightness."""
    obs, refs = x[0], x[1:]
    mean = refs.mean(0)
    out = [mean]
    for g in gradients(obs):
        votes = np.stack([cv2.blur((ref-mean)*g, (25, 25)) for ref in refs])
        for idx in [votes.argmin(0), votes.argmax(0)]:
            out.append(np.take_along_axis(refs, idx[None], 0)[0])
    return np.stack(out, -1)-obs[..., None]


def patches(y, step):
    p = np.pad(y, 3, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(p, (7, 7))[::step, ::step]
    return (windows-y[::step, ::step, None, None]).reshape(-1, 49)


def fit(bursts):
    stats = np.zeros((48, 54, 54), dtype='d')
    for row in bursts:
        x = row.astype('f')
        ids = bins(x[0])[::6, ::6].ravel()
        p = patches(x[0], 6)
        z = np.hstack((p, targets(x)[::6, ::6].reshape(-1, 5)))
        order = ids.argsort()
        blocks = np.split(z[order], np.cumsum(np.bincount(ids, minlength=48))[:-1])
        for j, block in enumerate(blocks):
            stats[j] += block.T@block
    a = stats[:, :49, :49]
    ridge = np.trace(a, axis1=1, axis2=2)*.00015+1.
    return np.linalg.solve(a+ridge[:, None, None]*np.eye(49), stats[:, :49, 49:]).astype('f')


def render(y, weights):
    if (y.ndim != 2 or y.dtype != np.float32 or weights.shape != (48, 49, 5)
            or not np.isfinite(weights).all() or not np.isfinite(y).all()):
        raise ValueError("Need finite float32 luminance and 48 banks of local filters")
    ids = bins(y).ravel()
    p = patches(y, 1)
    out = np.empty((len(ids), 5), dtype='f')
    for j, w in enumerate(weights):
        idx = np.flatnonzero(ids == j)
        out[idx] = p[idx]@w
    fields = np.moveaxis(out.reshape(*y.shape, 5), -1, 0)
    mean = fields[0].clip(-48, 48)
    # Suppress discontinuities at bin boundaries in the displacement channels.
    return y+mean+np.stack([cv2.GaussianBlur((q-fields[0]).clip(-32, 32),
                                               (0, 0), 1.) for q in fields])

"""Offline evaluation only. Never give this module or its targets to the generator."""
import numpy as np

from portrait_texture_alignment import descriptors


class TextureSearch:
    """Score complete addresses, including cross terms near both strip boundaries.

    Luminance quantization is pixel-local. The subsequent bandpass is linear
    up to floating point roundoff. Accumulate in double precision, then
    recompute shortlisted distances on the actual rendered candidate.
    """

    def __init__(self, catalog):
        self.shape = catalog.shape
        self.base = descriptors(catalog.anchor).astype(float)
        self.terms = []
        for axis, size in enumerate(self.shape):
            rows = []
            address = [0, 0, 0]
            for j in range(size):
                address[axis] = j
                rows.append(descriptors(catalog.render(address))-self.base)
            self.terms.append(np.stack(rows))
        self.quadratic = []
        for j in range(9):
            blocks = [np.concatenate([t[:, j], t[:, 4]], axis=1) for t in self.terms]
            a, b, c = blocks
            self.quadratic.append((blocks, 2*(a@b.T), 2*(a@c.T), 2*(b@c.T)))

    def errors(self, target):
        ref = descriptors(target).astype(float)
        out = np.full(self.shape, np.inf)
        for j, (blocks, ab, ac, bc) in enumerate(self.quadratic):
            bias = np.concatenate([self.base[j]-ref[4], self.base[4]-ref[8-j]])
            a, b, c = [(m*m).sum(axis=1)+2*(m@bias) for m in blocks]
            d = (bias@bias+a[:, None, None]+b[None, :, None]+c[None, None, :]
                 +ab[:, :, None]+ac[:, None, :]+bc[None, :, :])
            np.minimum(out, d, out=out)
        return np.sqrt(np.maximum(0., out)/(2*ref.shape[1]))


def proxy_geometry(states, shape, scales):
    """Diagnostic only. Linear motion estimates cannot replace landmark evaluation."""
    if (np.shape(states) != (5, 6) or not np.isfinite(states).all()
            or tuple(shape) != (45, 45, 45) or np.shape(scales) != (6,)):
        raise ValueError("Expected all 45 distinct modes in each band")
    result = []
    for group in (slice(0, 2), slice(2, 3), slice(3, 6)):
        modes = []
        for state in states:
            lid = min(2.6, max(0., state[0])*.19)
            gap = min(6., max(0., state[4])*.36)
            one = np.array([lid, 0, 8, 0, gap, 0])
            two = np.array([0, 3., 4., 9., 0, 4.])
            for change in (0., -one, one, -two, two, 0., 0., 0., 0.):
                modes.append(((state+.60*change)/scales)[group])
        result.append(np.stack(modes))
    return result


def estimate_error(parts, target):
    a, b, c = [((x-target[s])**2).sum(axis=1) for x, s in zip(
        parts, (slice(0, 2), slice(2, 3), slice(3, 6)))]
    return np.sqrt((a[:, None, None]+b[None, :, None]+c[None, None, :])/6.)

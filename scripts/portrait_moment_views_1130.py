"""Attach prior detail to alternate moment decodings without changing the input."""
import cv2
import numpy as np
from portrait_strip_camera_1119 import observe, project


def render(obs, center, decoded):
    if (decoded.shape != (7, 512, 512) or not np.isfinite(decoded).all()
            or decoded.dtype != np.float32 or not np.array_equal(observe(center), obs)):
        raise ValueError('invalid phase proposals')
    y, x = np.indices(center.shape[:2], dtype='f')
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    def smooth(a):
        return cv2.GaussianBlur(a, (0, 0), 2.)
    def avg(a):
        return cv2.boxFilter(a, -1, (13, 13))
    ref = smooth(decoded[0])
    dx = cv2.Sobel(ref, -1, 1, 0, scale=.125)
    energy = avg(dx*dx)+.6
    views = []
    for sample in decoded[1:]:
        shift = smooth(sample)-ref
        # One-dimensional least-squares alignment of the fine component.
        flow = 6.*np.tanh(avg(shift*dx)/(6.*energy))
        aligned = cv2.remap(gray, x+flow, y, cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT101)
        change = aligned-gray
        delta = shift+.85*(change-smooth(change))
        views.append(project(obs, center.astype('f')+delta[..., None]))
    return np.stack(views)


def retain(size, scores, quality, minimum, edges):
    """Only add individually eligible, distinct views to an already accepted group."""
    from portrait_exposure_replay_1038 import choose
    if (len(scores) != size+6 or len(quality) != len(scores)
            or not 0 <= size <= 6 or not np.isfinite(quality).all()
            or not np.isfinite(minimum) or minimum < 0):
        raise ValueError('inconsistent report')
    links = {tuple(p) for p in edges}
    if any((j, k) not in links for k in range(size) for j in range(k)):
        raise ValueError('inconsistent anchor group')
    values = [s if j >= size and quality[j] >= minimum
              and all((k, j) in links for k in range(size)) else None
              for j, s in enumerate(scores)]
    return list(range(size))+choose(values, sorted(links))
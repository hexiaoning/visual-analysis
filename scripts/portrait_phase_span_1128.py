"""Select the smallest mutually visible span around a supported center."""
import cv2
import numpy as np

from portrait_strip_camera_1119 import observe, project


def sweep(obs, center, prior):
    if (obs.shape != (128, 32, 3) or obs.dtype != np.uint8
            or not np.array_equal(observe(center), obs)
            or not np.array_equal(observe(prior), obs)):
        raise ValueError("expected two projected centers and the same observation")
    y, x = np.indices((512, 512), dtype='f')
    side = np.tanh((x-256.)/28.)
    face = np.exp(-.5*(((y-294.)/114.)**6+((x-256.)/131.)**6))
    # Couple the motion across the eyes, cheeks and lips, transitioning at the nose.
    field = side*face*np.tanh((302.-y)/29.)
    views = [center, prior]
    for span in (5., 7., 9.):
        for base in (center, prior):
            for sign in (-1., 1.):
                p = cv2.remap(base, x+sign*span*field, y, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT101)
                views.append(project(obs, p))
    return np.stack(views)


def choose(report, minimum):
    """Anchor first. Require all edges, with both signs at a common scale."""
    quality, scores = report['coherence'], report['scores']
    if (len(quality) != 14 or len(scores) != 14 or not np.isfinite(quality).all()
            or not np.isfinite(minimum) or minimum < 0
            or any(v is not None and not np.isfinite(v) for v in scores)):
        raise ValueError("invalid calibration or scores")
    edges = {tuple(p) for p in report['directional']}
    def valid(j):
        return scores[j] is not None and quality[j] >= minimum
    center = next((j for j in (0, 1) if valid(j)), None)
    anchors = [] if center is None else [center]
    def compatible(j):
        return valid(j) and all((c, j) in edges for c in anchors)
    for j in (2, 6, 10):
        pairs = [(a, b) for a in (j, j+2) for b in (j+1, j+3)
                 if compatible(a) and compatible(b) and tuple(sorted((a, b))) in edges]
        if pairs:
            a, b = max(pairs, key=lambda p: (sum((k-j)//2 == 0 for k in p),
                                              min(scores[k] for k in p)))
            return [*anchors, a, b]
    return anchors

def transport(obs, center, prior):
    """Compensate the attenuation of moved edges after projection.

    Keep the source texture at the hypothesized location. Extrapolate only
    the smoothed change in shading and clip its magnitude at sharp contours.
    """
    if (obs.shape != (128, 32, 3) or obs.dtype != np.uint8
            or not np.array_equal(observe(center), obs)
            or not np.array_equal(observe(prior), obs)):
        raise ValueError("expected two projected centers and the same observation")
    y, x = np.indices((512, 512), dtype='f')
    side = np.tanh((x-256.)/28.)
    face = np.exp(-.5*(((y-294.)/114.)**6+((x-256.)/131.)**6))
    field = side*face*np.tanh((302.-y)/29.)
    views = [center, prior]
    for gain in (1.15, 1.55, 1.95):
        for base in (center, prior):
            src = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype('f')
            for sign in (-1., 1.):
                p = cv2.remap(base, x+sign*5.*field, y, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT101)
                change = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)-src
                mid = cv2.GaussianBlur(change, (0, 0), 1.15)
                boost = gain*32.*np.tanh(mid/32.)
                views.append(project(obs, p+boost[..., None]))
    return np.stack(views)

def bounded(obs, center):
    """Restrict the expansion to eye and lip neighborhoods with local support."""
    if not np.array_equal(observe(center), obs):
        raise ValueError('center does not replay')
    y, x = np.indices((512, 512), dtype='f')
    def region(u, v, w, h):
        return np.exp(-.5*(((x-u)/w)**4+((y-v)/h)**4))
    upper = region(193, 230, 50, 33)+region(319, 230, 50, 33)
    lower = region(256, 365, 81, 39)
    field = np.tanh((x-256.)/28.)*(upper-lower)
    src = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    kernel = np.ones((9, 19), 'uint8')
    high, low = cv2.dilate(src, kernel), cv2.erode(src, kernel)
    views = [center]
    for sign in (-1., 1.):
        p = cv2.remap(center, x+sign*6.*field, y, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT101)
        q = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        mid = cv2.GaussianBlur(q-src, (0, 0), 1.6)
        gain = np.minimum(1., (high-low)/55.)
        delta = np.clip(1.15*gain*mid, low-q, high-q)
        views.append(project(obs, p+delta[..., None]))
    return np.stack(views)
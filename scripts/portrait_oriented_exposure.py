"""Orientation-conditioned local prediction with coherent exposure labels."""
import cv2
import numpy as np

REGIONS = ((72, 89), (120, 89), (96, 112), (96, 140))
MODES = 9
CLASSES = 9


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def orientation(gray):
    """Eight unsigned edge orientations and one weak/isotropic class."""
    dy, dx = np.gradient(_blur(gray, .75))
    c = _blur(dx*dx-dy*dy, 2.)
    s = _blur(2*dx*dy, 2.)
    power = _blur(dx*dx+dy*dy, 2.)
    index = np.rint(np.arctan2(s, c)*(4/np.pi)).astype('i') % 8
    return np.where(np.hypot(c, s) > .4*power+1., index, 8)


def _patches(gray):
    padded = np.pad(gray, 3, mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, (7, 7))


def labels(gray, frames):
    """Order by four displacement projections shared across the whole crop."""
    if (gray.shape != (192, 192) or frames.shape != (4, 192, 192)
            or not np.isfinite(gray).all() or not np.isfinite(frames).all()):
        raise ValueError("Expected finite 192px observation and four training frames")
    y, x = np.indices(gray.shape, dtype='f')
    dy, dx = np.gradient(_blur(gray, .9))
    def area(cx, cy, rx, ry):
        return np.exp(-.5*(((x-cx)/rx)**2 + ((y-cy)/ry)**2))

    face = area(96, 107, 37, 39)
    eyes = area(72, 89, 14, 7)+area(120, 89, 14, 7)
    lips = area(96, 140, 20, 9)
    axes = np.stack([dx*face, dy*face, dy*eyes*(y-89), dy*lips*(y-140)])
    residual = frames-frames.mean(0)
    # Tied frames share weight. Reordering the four training frames must
    # not change the interpretation of a response.
    scores = axes.reshape(4, -1) @ residual.reshape(4, -1).T
    membership = [np.ones(4, dtype='f')]
    for row in scores:
        membership.extend([(row == row.min()), (row == row.max())])
    probs = np.array(membership, dtype='f')
    return probs/probs.sum(1, keepdims=True)


def moments(gray, frames):
    """Fit local luminance residuals with one shared state per target frame."""
    weights = labels(gray, frames)
    patches = _patches(gray)[56:160:2, 38:154:2].reshape(-1, 49)
    obs = gray[56:160:2, 38:154:2].reshape(-1, 1)
    targets = (weights @ frames[:, 56:160:2, 38:154:2].reshape(4, -1)).T-obs
    diff = patches-obs
    scale = np.sqrt(np.mean(diff*diff, axis=1, keepdims=True)+25.)
    a, b = (diff/scale).astype('d'), (targets/scale).astype('d')
    kind = orientation(gray)[56:160:2, 38:154:2].ravel()
    stats = []
    for j in range(CLASSES):
        subset = a[kind == j]
        stats.append((subset.T @ subset, subset.T @ b[kind == j]))
    return tuple(np.stack(t) for t in zip(*stats))


def solve(gram, cross, ridge, shared):
    if (gram.shape != (CLASSES, 49, 49) or cross.shape != (CLASSES, 49, MODES)
            or not np.isfinite(gram).all() or not np.isfinite(cross).all()
            or not np.isfinite([ridge, shared]).all() or ridge <= 0 or not 0 <= shared <= 1):
        raise ValueError("Invalid moments or shrinkage")
    g = (1-shared)*gram+shared*gram.mean(axis=0)
    b = (1-shared)*cross+shared*cross.mean(axis=0)
    diagonal = np.maximum(1., np.trace(g, axis1=1, axis2=2)/49)
    return np.linalg.solve(g+ridge*diagonal[:, None, None]*np.eye(49), b)


def proposals(observed, prior, filters):
    if (any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (observed, prior))
            or filters.shape != (CLASSES, 49, MODES) or not np.isfinite(filters).all()):
        raise ValueError("Expected 512px BGR8 crops and finite local filters")
    small = cv2.resize(observed.astype('f'), (192, 192), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kind = orientation(gray)
    bank = _patches(gray).reshape(-1, 49)-gray.reshape(-1, 1)
    residual = np.zeros((len(bank), MODES), dtype='f')
    for j in range(CLASSES):
        select = kind.ravel() == j
        residual[select] = bank[select] @ filters[j]
    y, x = np.indices(gray.shape, dtype='f')
    feather = np.clip((1.4-np.hypot((x-96)/56, (y-108)/52))/.45, 0., 1.)
    base = _blur(observed.astype('f'), 1.15)
    detail = prior.astype('f') - _blur(prior.astype('f'), 1.4)
    for response in residual.T:
        delta = cv2.resize(feather*response.reshape(gray.shape), (512, 512),
                           interpolation=cv2.INTER_CUBIC)
        yield np.clip(np.rint(base+detail+delta[..., None]), 0, 255).astype('uint8')

def preview_difference(first, second):
    """Second-largest regional discrepancy at 144px after a common shift.

    Independently remove mean and contrast in both directions. Require the
    discrepancy to survive alignment; no face identity interpretation.
    """
    def resize(pic):
        if pic.ndim != 3 or pic.shape[2] != 3 or pic.dtype != np.uint8:
            raise ValueError("Expected a BGR8 image")
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
        return cv2.resize(y.astype('f'), (144, 144), interpolation=cv2.INTER_AREA)

    def normalize(p):
        d = p-p.mean(axis=(-1, -2), keepdims=True)
        return d/np.maximum(8., np.sqrt(np.mean(d*d, axis=(-1, -2), keepdims=True)))

    a, b = resize(first), resize(second)
    differences = []
    for u, v in REGIONS:
        x, y = int(.75*u), int(.75*v)
        # One 144px preview pixel covers about 3.56 output pixels.
        def window(image):
            block = image[y-14:y+14, x-18:x+18]
            return normalize(np.lib.stride_tricks.sliding_window_view(block, (22, 30)))
        left, right = window(a), window(b)
        d1 = np.mean((left[3, 3]-right)**2, axis=(-1, -2))
        d2 = np.mean((right[3, 3]-left)**2, axis=(-1, -2))[::-1, ::-1]
        differences.append(np.minimum(d1, d2))
    return float(np.sqrt(np.sort(differences, axis=0)[-2].min()))

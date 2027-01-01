"""Test alternative textures whose weighted motion projections cancel."""
import cv2
import numpy as np

from portrait_curve_replay_1027 import choose
from portrait_echo_1008 import fit


def split(path, weights):
    """Bisect the exposure mass along the principal direction of motion."""
    if len(path) == len(weights) == 0:
        return [[(0, 0, 1.)]]*2
    pts, w = np.asarray(path), np.asarray(weights, dtype=float)
    if (pts.shape != (len(weights), 2) or w.ndim != 1 or not np.isfinite(w).all()
            or not np.issubdtype(pts.dtype, np.integer) or np.max(abs(pts)) > 64
            or w.min() < 0 or w.sum() <= 0):
        raise ValueError('Expected bounded integer offsets with positive exposure mass')
    w = w/w.sum()
    centered = pts-w@pts
    direction = np.linalg.eigh((centered.T*w)@centered)[1][:, -1]
    left, right = [], []
    mass = .5
    for i in np.argsort(centered@direction, kind='stable'):
        a = min(mass, w[i])
        mass -= a
        for part, amount in ((left, a), (right, w[i]-a)):
            if amount > 0:
                part.append((*map(int, pts[i]), float(2*amount)))
    return left, right


def project(x, kernel):
    return sum(w*np.roll(x, (dy, dx), axis=(0, 1)) for dx, dy, w in kernel)


def cancel(delta, kernels):
    a, b = kernels
    return project(delta, b), -project(delta, a)


def gray(pic):
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def propose(raw, prior, alternative):
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (raw, prior, alternative)):
        raise ValueError('Expected aligned BGR8 crops')
    rec = fit(raw, prior)
    a, b = split(rec['path'], rec['weights'])
    y, x = np.indices((512, 512), dtype='f')
    mask = np.clip(np.minimum.reduce((x-96, 416-x, y-128, 448-y))/48, 0, 1)
    diff = gray(alternative)-gray(prior)
    seed = mask*np.clip(diff-cv2.GaussianBlur(diff, (0, 0), 7.), -42., 42.)
    u, v = cancel(seed, (a, b))
    def render(change):
        return np.clip(np.rint(prior.astype('f')+change[..., None]), 0, 255).astype('uint8')
    first, second = render(u), render(v)
    error = .5*(project(gray(first)-gray(prior), a)+project(gray(second)-gray(prior), b))
    return [prior, first, second], float(np.sqrt(np.mean(error**2)))


def guard(raw, pics, record, detect):
    """Preserve a viable prior and require support for independent additions."""
    from portrait_phase_ensemble_1026 import local_detail, unsupported_texture
    from portrait_aligned_novelty_1020 import distinct
    from portrait_retain_anchor import distinct_views

    strength = np.stack([local_detail(pic) for pic in pics])
    ids = []
    different = distinct_views(pics, raw)
    if min(record['eye'][0], record['train'][0]) >= .55 and detect(pics[0]) >= .32:
        ids.append(0)
    for j in sorted(range(1, len(pics)), key=lambda i: -record['eye'][i]):
        if (min(record['eye'][j], record['train'][j]) >= .55
                and record['edge'][j] >= .9*record['edge'][0]
                and np.all(strength[j] >= .9*strength[0])
                and unsupported_texture(pics[0], pics[j]) <= 1.
                and all(different(i, j) and distinct(pics[i], pics[j]) for i in ids)
                and detect(pics[j]) >= .32):
            ids.append(j)
    return dict(record, ids=ids, before=record['ids'], strength=strength.tolist())


def infer(raw, predict, detect):
    pics, error = propose(raw, *predict(raw))
    result = choose(raw, pics, detect)
    result['replay_change_rms'] = error
    return pics, guard(raw, pics, result, detect)
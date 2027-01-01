"""Transport local contrast onto single-frame evidence in overlapping windows."""
import cv2
import numpy as np

from portrait_curve_warp_1006 import warp


def quantiles(source, target, side=48):
    """Match empirical distributions, sharing one value across all ties."""
    if (source.shape != target.shape or source.ndim != 2 or
            not np.isfinite(source).all() or not np.isfinite(target).all()
            or side < 8 or side % 2 or min(source.shape) < side):
        raise ValueError("Expected paired finite planes and even window size")
    step = side//2
    win = np.outer(np.hanning(side), np.hanning(side)).astype('f')
    a, b = [np.pad(v, (step, 2*step), mode='reflect') for v in (source, target)]
    acc = np.zeros_like(a, dtype='f')
    weights = np.zeros_like(acc)
    for y in range(0, source.shape[0]+step, step):
        for x in range(0, source.shape[1]+step, step):
            s = np.s_[y:y+side, x:x+side]
            values, inv, counts = np.unique(a[s].ravel(), return_inverse=True, return_counts=True)
            sorted_b = np.sort(b[s].ravel())
            means = np.add.reduceat(sorted_b.astype('d'), counts.cumsum()-counts)/counts
            # Narrow observed ranges cannot justify large inferred jumps.
            shift = np.clip(means-values, -20., 20.)
            delta = shift[inv].reshape(side, side)
            acc[s] += win*(delta-delta.mean())
            weights[s] += win
    crop = np.s_[step:-2*step, step:-2*step]
    return source+acc[crop]/np.maximum(weights[crop], 1.e-6)


def refine(clean, prior, strength):
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (clean, prior)):
        raise ValueError("Expected aligned color crops")
    if not 0 <= strength <= 1:
        raise ValueError("Invalid evidence weight")
    a, b = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (clean, prior)]
    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)
    # Retain prior microtexture. Local ordering only affects structural bands.
    low = blur(a, 9.)
    measured = blur(a, .9)-low
    fine = blur(b, .9)
    detail = fine-blur(b, 9.)
    guide = measured*strength+detail*(1.-strength)
    q = quantiles(np.rint(guide*2.)*.5, detail)
    correction = q-detail+strength*(low-blur(b, 9.))
    return np.rint(prior.astype('f')+correction[..., None]).clip(0, 255).astype('uint8')


def propose(clean, bank, pts, target):
    raw = [refine(clean, bank[j], .55) for j in (2, 3)]
    aligned = [refine(clean, warp(bank[j], pts[j], target), .85) for j in (2, 3)]
    return raw+aligned


def coverage(clean, pictures, points):
    """Geometric mean of weakest and typical region agreement and edge clarity."""
    from portrait_pose_parts_1005 import regions
    windows = regions(points) <= 1
    if not windows.any((1, 2)).all():
        raise ValueError("Landmark outside crop")

    def cues(p):
        y = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        def grad(s):
            z = cv2.GaussianBlur(y, (0, 0), s)
            return np.stack([cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (0, 1)], -1)
        a, b = grad(1.), grad(3.)
        # Fine energy with the same sign as the broader transition.
        strength = np.maximum(0., (a*b).sum(2))/np.sqrt((b*b).sum(2)+1.)
        return [(b[w], float(strength[w].mean())) for w in windows]

    observation = cues(clean)
    rows = []
    for image in pictures:
        row = []
        for (f, _), (v, sharp) in zip(observation, cues(image)):
            match = (f*v).sum()/np.sqrt((f*f).sum()*(v*v).sum()+1.)
            row.append((float(match), sharp))
        rows.append(row)
    data = np.array(rows)
    rel = data[:, :, 1]/np.maximum(data[:, :, 1].max(0), .01)
    merit = np.maximum(data[:, :, 0], 0.)*rel
    return np.sqrt(merit.min(1)*merit.mean(1))


def merge(clean, pictures, points, eligible):
    from portrait_retain_anchor import distinct_views
    if len(pictures) != 8 or len(eligible) != 8:
        raise ValueError("Expected two banks of four")
    scores = coverage(clean, pictures, points)
    different = distinct_views(pictures, clean)
    ids = []
    for j in np.argsort(-scores, kind='stable').tolist():
        if eligible[j] and scores[j] > 0 and all(
                j % 2 != k % 2 and different(j, k) for k in ids):
            ids.append(j)
    return ids, scores.tolist()
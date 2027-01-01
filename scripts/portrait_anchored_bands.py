"""Anchored multi-scale detail proposals for a single observed portrait."""
import cv2
import numpy as np

from portrait_guided_phase import edge_strength


def _mean(x):
    return cv2.boxFilter(x, -1, (23, 23))


def _levels(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8 portrait")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    stack = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in (1., 2.5, 6., 13.)]
    return [u-v for u, v in zip(stack, stack[1:])]


def _cosine(x, y):
    return _mean(x*y)/np.sqrt((_mean(x*x)+.25)*(_mean(y*y)+.25))


def anchored(observed, first, second, valid):
    """Split each model band into input-aligned and locally unexplained parts.

    The input determines the geometry. Agreement between the two generated
    views alone is insufficient to open the detail gate. Return three budgets,
    each containing one hypothesis per generator view.
    """
    if valid.shape != (512, 512) or valid.dtype != bool:
        raise ValueError("Expected boolean support mask")
    source, a, b = map(_levels, (observed, first, second))
    y, x = np.ogrid[:512, :512]
    # Reduce transfer outside the inner face, especially near ears and clothing.
    face = np.clip((1.12-((x-256)/178)**2-((y-286)/203)**2)*3., 0., 1.).astype('f')
    face *= cv2.blur(valid.astype('f'), (25, 25))*valid
    corrections = np.zeros((3, 2, 512, 512), 'f')
    for j, (gain, transfer) in enumerate(((.55, 1.), (.6, .92), (.28, .58))):
        u = source[j]
        power = _mean(u*u)
        common = np.clip(_cosine(a[j], b[j]), 0., 1.)
        for k, levels in enumerate((a, b)):
            v = levels[j]
            support = np.clip((_cosine(source[j+1], levels[j+1])-.12)/.65, 0., 1.)
            slope = _mean(u*v)/(power+.04)
            residual = v-slope*u
            rms = np.sqrt(_mean(residual*residual)+.04)
            # Bound new detail against both observed contrast and broader edges.
            limit = np.sqrt(power+.20*_mean(source[j+1]**2)+.04)
            aligned = (slope-1.).clip(0., gain)*u
            for n, budget in enumerate((.45, 1., 2.)):
                novel = residual*np.minimum(1., budget*limit/rms)
                corrections[n, k] += support*(aligned+transfer*(.6+.4*common)*novel)
    return np.stack([np.rint(observed+(face*d.clip(-60, 60))[..., None]).clip(0, 255)
                     for d in corrections.reshape(-1, 512, 512)]).astype('uint8')


def choose(pictures, coarse, fine, distinct):
    """Prefer sharp supported views and consider only distinct alternatives."""
    c, f = np.asarray(coarse, float), np.asarray(fine, float)
    if (not len(pictures) or c.shape != (len(pictures),) or f.shape != c.shape
            or not np.isfinite([c, f]).all() or min(c.min(), f.min()) < 0
            or max(c.max(), f.max()) > 1):
        raise ValueError("Expected aligned, finite unit scores")
    edges = np.array([edge_strength(q) for q in pictures])
    quality = edges*c*f**.5
    order = np.argsort(-quality, kind='stable').tolist()
    keep = []
    for j in order:
        if (c[j] >= .75 and f[j] >= .80 and edges[j] > 0
                and all(distinct(j, k) for k in keep)):
            keep.append(j)
        if len(keep) == 2:
            break
    return keep, order, edges.tolist()


def inner_face(observed, aligned, anchor, valid, strength):
    """Preserve original surroundings and transfer only local facial contrast."""
    if valid.shape != (512, 512) or valid.dtype != bool or not 0 <= strength <= 1:
        raise ValueError("Invalid support or transfer strength")
    if any(q.shape != (512, 512, 3) or q.dtype != np.uint8
           for q in (observed, aligned, anchor)):
        raise ValueError("Expected aligned BGR8 portraits")
    y, x = np.ogrid[:512, :512]
    d = ((x-256)/173)**2+((y-294)/196)**2
    mask = np.clip((1.-d)/.44, 0., 1.).astype('f')
    mask = mask*mask*(3.-2.*mask)*valid*cv2.blur(valid.astype('f'), (25, 25))
    delta = aligned.astype('f')-anchor
    local = delta-cv2.GaussianBlur(delta, (0, 0), 8.)
    change = anchor.astype('f')-observed+strength*local
    return np.rint(observed+mask[..., None]*change).clip(0, 255).astype('uint8')


def preferred_group(anchored_ids, inner_ids):
    """Keep the chosen inner-face set intact; fall back if its views all failed."""
    if inner_ids:
        return 'inner', list(inner_ids)
    return 'bank', list(anchored_ids)


def partial_contours(pictures, valid):
    """Diagnostic only. Report per-region support; never certify missing regions."""
    if valid.shape != (512, 512) or valid.dtype != bool or not len(pictures):
        raise ValueError("Expected a support mask and observed image last")
    good = cv2.erode(valid.astype('uint8'), np.ones((17, 17), 'uint8')).astype(bool)
    gradients = []
    for image in pictures:
        y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
        z = cv2.GaussianBlur(y, (15, 15), 1.6)
        gradients.append(np.stack([cv2.Sobel(z, -1, j, 1-j) for j in (0, 1)], 2))
    gradients = np.stack(gradients)
    scores = []
    counts = []
    for x, y, width in ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)):
        region = np.s_[y:y+88, x:x+width]
        mask = good[region]
        counts.append(int(mask.sum()))
        if counts[-1]:
            q = gradients[:, y:y+88, x:x+width][:, mask].reshape(len(pictures), -1)
            lengths = np.linalg.norm(q, axis=1)
            if lengths[-1] > 1.e-6:
                q /= np.maximum(lengths[:, None], 1.e-6)
                scores.append(q@q[-1])
    return counts, np.mean(scores, axis=0) if scores else None

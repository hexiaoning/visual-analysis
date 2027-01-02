"""Recover face gradients supported by independent decoders and the observation."""
import cv2
import numpy as np

from portrait_phase_volume_1107 import costs, beliefs, fields, render
from portrait_exposure_replay_1038 import choose


def gradient(a):
    return np.stack([np.diff(a, axis=1, append=a[:, -1:]),
                     np.diff(a, axis=0, append=a[-1:])], -1)


def solve(base, g, penalty=.025):
    """Least squares integration with Neumann boundaries and a low frequency anchor."""
    if (base.ndim != 2 or g.shape != (*base.shape, 2) or not np.isfinite(base).all()
            or not np.isfinite(g).all() or not 0. < penalty <= 1.):
        raise ValueError("expected finite anchor, gradient and positive penalty")
    h, w = base.shape
    g = g.astype('f')
    g[:, -1, 0] = 0.
    g[-1, :, 1] = 0.
    rhs = penalty*base.astype('f')-g.sum(2)
    rhs[:, 1:] += g[:, :-1, 0]
    rhs[1:] += g[:-1, :, 1]
    y, x = np.indices(base.shape, dtype='f')
    eigen = penalty+4.*(np.sin(np.pi*x/(2*w))**2+np.sin(np.pi*y/(2*h))**2)
    return cv2.idct(cv2.dct(rhs)/eigen)


def gray(pic):
    return cv2.cvtColor(pic.astype('f'), cv2.COLOR_BGR2GRAY)


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def energy(a, b):
    return cv2.boxFilter(np.einsum('ijk,ijk->ij', a, b), -1, (19, 19))


def similarity(a, b):
    return np.clip(energy(a, b)/np.sqrt((energy(a, a)+.18)*(energy(b, b)+.18)), 0., 1.)


def fuse(raw, aligned, valid, *, floor=.22):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or
            aligned.shape != (4, *raw.shape) or aligned.dtype != raw.dtype
            or valid.shape != raw.shape[:2] or not np.isfinite(valid).all()
            or not 0 <= floor <= 1):
        raise ValueError("expected input, both orientations of two decoders and mask")
    y = gray(raw)
    anchor = gradient(blur(y, .65))
    measured = gradient(blur(y, 1.8))
    direction = [gradient(blur(gray(p), 1.8)) for p in aligned]
    sharp = [gradient(gray(p)) for p in aligned]
    strength = np.sqrt(energy(anchor, anchor)+.18)
    typical = np.median([np.sqrt(energy(g, g)+.18) for g in sharp], 0)
    gain = np.clip(typical/strength, 1., 2.2)
    observed = anchor*gain[..., None]
    results = []
    for i, pic in enumerate(aligned):
        # Only compare against the other architecture, never the mirror of itself.
        others = (2, 3) if i < 2 else (0, 1)
        cross = np.maximum.reduce([similarity(direction[i], direction[j]) for j in others])
        detail = np.maximum.reduce([similarity(sharp[i], sharp[j]) for j in others])
        source = similarity(measured, direction[i])
        weight = floor+(1.-floor)*np.sqrt(cross*source)*(.20+.80*detail)
        target = observed+(sharp[i]-observed)*weight[..., None]
        base = gray(pic)
        low = y+.4*blur(base-y, 6.)
        final = solve(low, target)
        color = raw.astype('f')+.45*(pic.astype('f')-raw)
        color += (final-gray(color))[..., None]
        result = np.rint(color).clip(0, 255).astype('uint8')
        result[valid < .999] = raw[valid < .999]
        results.append(result)
    return np.stack(results)


def align(raw, priors, valid):
    views = []
    for prior in priors:
        p = beliefs(costs(raw, prior, valid))
        views.append(render(prior, valid, next(fields(p))))
    return np.stack(views)


def local_scores(raw, candidate, valid):
    """Independent normalized gradients in four small windows; no position search."""
    if valid.shape != (512, 512) or not np.isfinite(valid).all():
        raise ValueError("invalid support")
    scores = []
    for sigma in (1.25, 3.):
        a, b = [gradient(blur(gray(pic), sigma)) for pic in (raw, candidate)]
        row = []
        for x, y, w in ((193, 239, 42), (319, 239, 42), (256, 308, 45), (256, 371, 62)):
            roi = np.s_[y-26:y+26, x-w:x+w]
            keep = valid[roi] >= .999
            u, v = a[roi][keep], b[roi][keep]
            score = float((u*v).sum()/np.sqrt(((u*u).sum()+1.)*((v*v).sum()+1.)))
            row.append(score if keep.mean() >= .75 else 0.)
        scores.append(row)
    return np.mean(scores, axis=0)


def select(screen, scores):
    scores = np.asarray(scores)
    if scores.shape != (len(screen['rows']), 4) or not np.isfinite(scores).all():
        raise ValueError("expected four scores per candidate")
    values = []
    for x, r in zip(scores, screen['rows']):
        passed = r['clear'] and r['detector'] >= .32 and min(r['eye'], r['train']) >= .55
        values.append(float(x.min()+x.mean()+r['eye']+r['train']) if passed else None)
    # Each set alternates four source images. Different mixing strengths
    # of one source are not independent hypotheses.
    return choose(values, [(j, k) for j, k in screen['links'] if j%4 != k%4])


def joint_support(views, valid):
    """Score facial detail against the opposite decoder, using no reference pixels."""
    if (views.ndim != 4 or views.shape[1:] != (512, 512, 3) or len(views) < 4
            or len(views)%4 or views.dtype != np.uint8 or valid.shape != (512, 512)
            or not np.isfinite(valid).all()):
        raise ValueError("expected groups of four views and valid support")
    # Compare against the other decoder before any fusion with input pixels.
    mask = cv2.erode((valid >= .999).astype('uint8'), np.ones((13, 13), 'uint8'))
    result = []
    def detail(image):
        y = gray(image)
        a, b, c = [blur(y, sigma) for sigma in (1., 2.5, 6.)]
        return np.stack([y-a, a-b, b-c], 2)
    refs = [detail(q) for q in views[:4]]
    for j, pic in enumerate(views):
        z = detail(pic)
        row = []
        for x, y, w in ((193, 239, 42), (319, 239, 42), (256, 308, 45), (256, 371, 62)):
            roi = np.s_[y-26:y+26, x-w:x+w]
            keep = mask[roi] > 0
            a = z[roi][keep]
            values = []
            for k in ((2, 3) if j%4 < 2 else (0, 1)):
                b = refs[k][roi][keep]
                ratio = 2*(a*b).sum(0)/((a*a+b*b).sum(0)+.01*len(a)+1.e-6)
                values.append(float(ratio.mean()))
            row.append(np.mean(values) if keep.mean() >= .75 else 0.)
        result.append(row)
    return np.array(result)


def corroborated(screen, local, support):
    if np.shape(support) != (len(screen['rows']), 4) or not np.isfinite(support).all():
        raise ValueError("invalid cross-decoder support")
    return select(screen, .5*np.asarray(local)+.5*np.asarray(support))


def contour_strength(pic):
    """Measure the upper tail of coherent gradients within each feature."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    g = gradient(blur(gray(pic), 1.3))
    x, y = g[..., 0], g[..., 1]
    gap = np.hypot(blur(x*x-y*y, 1.8), blur(2*x*y, 1.8))
    values = []
    for u, v, w in ((193, 239, 42), (319, 239, 42), (256, 308, 45), (256, 371, 62)):
        values.append(np.sqrt(np.percentile(gap[v-26:v+26, u-w:u+w], 96)))
    return np.array(values)


def protect(screen, scores, strength):
    """Use a local contrast floor relative to the two GFPGAN orientations."""
    a = np.asarray(strength, float)
    if (a.shape != (len(screen['rows']), 4) or len(a) < 4 or not np.isfinite(a).all()
            or np.min(a) < 0):
        raise ValueError("expected four nonnegative local sharpness values per view")
    minimum = .72*np.minimum(a[0], a[1])
    rows = [dict(row, clear=bool(row['clear'] and np.all(q >= minimum)))
            for row, q in zip(screen['rows'], a)]
    return select(dict(screen, rows=rows), scores)
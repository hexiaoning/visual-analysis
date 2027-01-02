"""Transfer fine texture without replacing measured features in a deblurred face."""
import cv2
import numpy as np


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def gray(pic):
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)


def align(texture, observed):
    """Estimate a bounded correspondence and check the reverse displacement."""
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a, b = (blur(gray(q), 1.4) for q in (observed, texture))
    f = blur(solver.calc(a, b, None), 2.5)
    g = blur(solver.calc(b, a, None), 2.5)
    y, x = np.indices(a.shape, dtype='f')
    xy = np.stack([x, y], axis=-1)
    back = cv2.remap(g, xy+f, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    length = np.linalg.norm(f, axis=2)
    reliable = np.exp(-np.sum((back+f)**2, axis=2)/9.-(length/12.)**2)
    f *= np.minimum(1., 9./np.maximum(length, .01))[..., None]
    mapped = cv2.remap(texture.astype('f'), xy+f, None, cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT_101)
    return mapped, reliable


def _detail(observed, texture):
    """Use common gradients for tone, and supported high frequencies for detail."""
    if any(q.shape != (512, 512, 3) or q.dtype != np.uint8 for q in (observed, texture)):
        raise ValueError('expected aligned BGR8 portraits')
    decoded, reliable = align(texture, observed)
    a = observed.astype('f')
    x, y = gray(a), gray(decoded)
    u, v = [blur(t, 1.6)-blur(t, 5.) for t in (x, y)]
    corr = blur(u*v, 5.)/np.sqrt((blur(u*u, 5.)+4.)*(blur(v*v, 5.)+4.))
    confidence = reliable*np.clip(corr, 0., 1.)
    # Split the difference into three octave bands. Only allow a small
    # correction on the structural band, even where the two sources agree.
    delta = decoded-a
    f, g, h = [blur(delta, radius) for radius in (1.05, 2.3, 5.)]
    fine = (delta-f)*(.42+.64*reliable)[..., None]
    mid = (f-g)*(.06+.57*confidence)[..., None]
    broad = (g-h)*(.15*confidence)[..., None]
    patch = a+fine+mid+broad
    return np.rint(patch).clip(0, 255), decoded, reliable

def _constrained(observed, texture):
    """Protect the sign and local strength of edges recovered from motion."""
    candidate, mapped, confidence = _detail(observed, texture)
    z = observed.astype('f')
    # Keep decoder detail weaker than locally observed narrow edges.
    edge = z-blur(z, 1.25)
    residue = candidate-z
    support = blur(gray(edge)**2, 4.)
    power = blur(gray(residue)**2, 4.)
    scale = np.minimum(.6, .55*np.sqrt((support+1.)/(power+1.)))
    y = z+.25*edge+scale[..., None]*residue
    return np.rint(y).clip(0, 255), mapped, confidence

def transfer(observed, texture):
    """Replace smooth ringing while keeping high-frequency evidence from the input."""
    fine, mapped, confidence = _constrained(observed, texture)
    # Move the low pass image only part way where correspondence is uncertain.
    mix = (.38+.5*confidence)[..., None]
    color = mix*mapped+(1.-mix)*texture
    correction = blur(color-fine, 3.6)
    fused = np.rint(fine+.94*correction).clip(0, 255)
    residual = mapped-fused
    return np.rint(fused+.35*(residual-blur(residual, 2.))).clip(0, 255).astype('u1')


def select(rows, links, scores):
    """Prefer closer motion replay if exchanging a single competing hypothesis."""
    from portrait_display_probes_1115 import select as screen
    from portrait_mouth_guides_1222 import choose
    if len(rows) != len(scores) or not 1 <= len(rows) <= 3 or not np.isfinite(scores).all():
        raise ValueError('invalid replay scores')
    ids = choose(rows, links)
    edges = {tuple(sorted(e)) for e in links}
    for j in sorted(range(len(rows)), key=scores.__getitem__, reverse=True):
        if j in ids or not screen([rows[j]], []) or rows[j]['clarity'] <= 0:
            continue
        overlaps = [i for i in ids if tuple(sorted((i, j))) not in edges]
        if len(overlaps) == 1 and scores[j] >= scores[overlaps[0]]+.03:
            ids[ids.index(overlaps[0])] = j
    return ids


def candidates(raw, decode, cal, detect, vectors):
    from portrait_carrier_1203 import evaluate
    from portrait_local_transfer_1223 import restore, line, score
    z, params = restore(raw)
    pool = [decode(raw)]
    if not np.array_equal(raw, z):
        pool.append(decode(z))
        pool.append(transfer(z, pool[-1]))
    pool = np.stack(pool)
    rep = evaluate(raw, pool, cal, detect, vectors)
    matches = [score(raw, q, line(*params[:2])) for q in pool] if len(pool)>1 else [0.]
    ids = select(rep['rows'], rep['links'], matches)
    return pool[ids], dict(rep, ids=ids, motion=params, replay=matches)
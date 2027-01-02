"""Single-image mouth and eye hypotheses for aligned blurred portraits."""
import cv2
import numpy as np
from portrait_carrier_1203 import byte, evaluate
from portrait_shape_statistics import frame


def lips(base, landmarks, change):
    """Warp the two lip contours apart or together along their local normal."""
    if base.shape != (512, 512, 3) or base.dtype != np.uint8:
        raise ValueError("expected aligned BGR8")
    frame(landmarks)
    if not -10 <= change <= 10:
        raise ValueError("unsupported mouth displacement")
    pts = np.asarray(landmarks, dtype='f')
    axis = pts[82]-pts[76]
    width = np.linalg.norm(axis)
    axis /= width
    normal = np.array([-axis[1], axis[0]], dtype='f')
    center = (pts[90]+pts[94])*.5
    if axis[0] < .8 or not (120 < center[0] < 392 and 275 < center[1] < 440):
        raise ValueError("unstable lip landmarks")
    yy, xx = np.indices((512,512), dtype='f')
    dx, dy = xx-center[0], yy-center[1]
    u = (dx*axis[0]+dy*axis[1])/(width*.54)
    v = dx*normal[0]+dy*normal[1]
    field = np.clip(1-u*u, 0, 1)*np.clip(1-(v/49.)**2, 0, 1)**2
    displacement = change*field*np.tanh(v/10.)
    seed = cv2.remap(base, xx-displacement*normal[0], yy-displacement*normal[1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    if change > 0:
        opening = np.clip(change*.68*field-abs(v)+.5, 0., 1.)*field
        seed = byte(seed*(1.-.63*opening[..., None]))
    mask = np.clip(2.3*field, 0., 1.)[..., None]
    return seed, mask


def expand(raw, eyes, landmarks, decode):
    """Reuse the same two decoded mouths across eye states without changing context."""
    if eyes.shape != (4,512,512,3) or eyes.dtype != np.uint8:
        raise ValueError("expected anchor and three eye hypotheses")
    base = eyes[0]
    pool = list(eyes)
    for change in (-8., 8.):
        seed, mask = lips(base, landmarks, change)
        decoded = decode(byte(.8*seed.astype('f')+.2*raw.astype('f')))
        if decoded.shape != base.shape or decoded.dtype != base.dtype:
            raise ValueError("invalid decoder output")
        mouth = byte(mask*decoded+(1.-mask)*base)
        for eye in eyes:
            pool.append(np.where(mask>0, mouth, eye))
    return np.stack(pool)


def reconcile(raw, pool):
    """Attenuate unsupported local contrast changes while keeping fine texture."""
    from portrait_display_probes_1115 import inside
    if pool.shape != (12,512,512,3) or pool.dtype != np.uint8:
        raise ValueError("expected a 3x4 expression grid")
    base = pool[0]
    result = pool.copy()
    for j in (1,2,3,4,8):
        region = slice(0,285) if j < 4 else slice(285,512)
        parts = slice(0,2) if j < 4 else slice(3,4)
        def score(z):
            return min(inside(raw,z)[parts])
        if score(pool[j]) >= .62:
            continue
        difference = pool[j].astype('f')-base.astype('f')
        field = cv2.GaussianBlur(difference,(0,0),2.)
        for weight in (.16,.32,.48):
            q = byte(pool[j].astype('f')-weight*field)
            if score(q) >= .62:
                for k in (range(j,12,4) if j<4 else range(j,j+4)):
                    result[k,region] = q[region]
                break
    return result

def choose(rows, links):
    """Optimize a mutually distinct subset with a near-best representative."""
    from itertools import combinations
    from portrait_display_probes_1115 import select
    if not 1 <= len(rows) <= 16:
        raise ValueError("expected one to sixteen rows")
    # Reuse all individual gates and the existing .115 score window.
    ranked = select(rows, list(combinations(range(len(rows)), 2)))
    if not ranked:
        return []
    def merit(r):
        return (.35*r['match']+.25*np.mean(r['inner'])+.20*r['feature']
                +.10*r['detector']+.10*np.tanh(r['clarity']/2))
    scores = {j:merit(rows[j]) for j in ranked}
    allowed = {tuple(sorted(pair)) for pair in links}
    best = [ranked[0]]
    def value(ids):
        return (len(ids), sum(scores[i] for i in ids), scores[ids[0]])
    def visit(prefix, rest):
        nonlocal best
        if prefix and value(prefix)>value(best):
            best = prefix
        for n, i in enumerate(rest):
            if len(prefix)+len(rest)-n < len(best):
                break
            if not prefix and scores[i] < scores[ranked[0]]-.025:
                break
            visit(prefix+[i], [k for k in rest[n+1:] if tuple(sorted((i,k))) in allowed])
    visit([], ranked)
    return best


def screen(pic, matrix, locate, decode, cal, detect, vectors):
    """Run the entire search on one native-resolution crop and its alignment."""
    from portrait_eye_synthesis_1219 import screen_candidates
    raw = cv2.warpAffine(pic,matrix,(512,512),flags=cv2.INTER_CUBIC,borderMode=4)
    eyes, prior = screen_candidates(pic, matrix, decode, cal, detect, vectors)
    try:
        pool = expand(raw, eyes, locate(eyes[0]), decode)
    except ValueError as exc:
        if str(exc) not in ('Unreliable landmark geometry','unstable lip landmarks'):
            raise
        return eyes[prior['ids']], prior
    pool = reconcile(raw, pool)
    report = evaluate(raw, pool, cal, detect, vectors)
    report['ids'] = choose(report['rows'], report['links'])
    return pool[report['ids']], report
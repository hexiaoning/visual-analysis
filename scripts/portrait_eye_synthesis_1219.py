"""Parametric eye guides for a full-face offline decoder under saturated exposure."""
import cv2
import numpy as np

from portrait_glare_cover_1218 import (AREA, support, recover_visible, composite, forward,
                                      dark_support, continue_layer)


def guide(base, opening, gaze, tilt=0.):
    """Render soft eyelids in a face-aligned coordinate system, using no other portrait."""
    if base.shape != (512, 512, 3) or base.dtype != np.uint8:
        raise ValueError('expected aligned BGR8 portrait')
    if not 4 <= opening <= 14 or not -12 <= gaze <= 12 or not -5 <= tilt <= 5:
        raise ValueError('guide outside the synthesis range')
    pic = base[AREA].astype('f')
    mask = support()
    v, u = np.indices(mask.shape, dtype='f')
    for c, sign in ((86, -1), (218, 1)):
        x = (u-c)*sign
        y = v-76.+tilt*x/34.
        arch = np.maximum(0., 1.-(x/36.)**2)**.8
        top = -opening*arch
        bottom = .74*opening*arch
        extent = np.clip((37.-abs(x))*.5, 0., 1.)
        inside = np.clip(np.minimum(y-top, bottom-y)+.5, 0., 1.)*extent
        local = pic[86:102, c-27:c+27]
        tone = float(np.median(local))
        white = np.clip(tone+43., 115., 237.)*np.float32([.97, .99, 1.])
        iris = np.hypot(u-c-gaze, y+.9)
        eye = white*(1.-.36*np.exp(-.2*np.maximum(0., y-top)))[..., None]
        color = np.float32([32., 42., 58.])*np.clip(tone/150., .6, 1.2)
        pupil = color*np.clip((iris-3.)*.4, .2, 1.)[..., None]
        pupil *= (1.-.58*np.exp(-.5*(iris-10.)**2))[..., None]
        pupil += 155.*np.exp(-.3*((u-c-gaze+3.)**2+(y+4.)**2))[..., None]
        eye += (pupil-eye)*np.clip(11.-iris, 0., 1.)[..., None]
        pic += (eye-pic)*inside[..., None]
        lid = (.76*np.exp(-.22*(y-top)**2)+.21*np.exp(-.23*(y-bottom)**2)
               +.22*np.exp(-.12*(y-top+6.)**2))*extent
        pic *= 1.-np.clip(lid, 0., .88)[..., None]
    result = base.copy()
    result[AREA][mask] = np.rint(cv2.GaussianBlur(pic, (7, 7), 1.1)[mask]).clip(0, 255).astype('u1')
    return result


STATES = ((10., 0., 1.), (6., -8., 3.), (13., 8., -1.))


def candidates(obs, decode):
    if dark_support(obs):
        return continue_layer(obs)[None]
    base = recover_visible(obs)
    pool = []
    for state in STATES:
        seed = guide(base, *state)
        decoded = decode(seed)
        if decoded.shape != base.shape or decoded.dtype != np.uint8:
            raise ValueError('decoder output must be an aligned BGR8 portrait')
        q = composite(base, decoded[AREA])
        if not np.array_equal(forward(q), obs):
            raise RuntimeError('invalid replay')
        pool.append(q)
    return np.stack(pool)


def select(obs, pool, clarity, detect):
    """Retain only mutually distinct sharp proposals consistent with all visible bins."""
    from portrait_aligned_novelty_1020 import distinct
    from portrait_patch_posterior_1142 import disagreement, patches
    from portrait_retain_anchor import distinct_views
    from portrait_shape_veto_1043 import distance, layout
    if not 1 <= len(pool) <= 16 or not all(np.array_equal(forward(x), obs) for x in pool):
        raise ValueError('expected an exact replay pool')
    base = recover_visible(obs)
    novelty = distinct_views(pool, base)
    scores = [(float(clarity(x)), float(detect(x))) for x in pool]
    ids = []
    for j, (quality, confidence) in enumerate(scores):
        if (not np.isfinite([quality, confidence]).all() or quality <= 0.
                or not .32 <= confidence <= 1.):
            continue
        if all(distance(layout(pool[j]), layout(pool[k])) > .20
               and disagreement(patches(pool[j]), patches(pool[k])) > .30
               and distinct(pool[j], pool[k]) and novelty(j, k) for k in ids):
            ids.append(j)
    return ids, scores


def adjust(obs, pool, points):
    """Shift and scale generated eyes under a landmark prior, locking visible pixels."""
    if points.shape != (98, 2) or not np.isfinite(points).all():
        raise ValueError('expected 98 finite WFLW points')
    if not len(pool) or not all(np.array_equal(forward(x), obs) for x in pool):
        raise ValueError('invalid input pool')
    if dark_support(obs):
        return pool.copy()
    mask = support()
    feather = np.clip(cv2.distanceTransform(mask.astype('u1'), cv2.DIST_L2, 5)/10., 0., 1.)
    v, u = np.indices(mask.shape, dtype='f')
    mx, my = u.copy(), v.copy()
    for c, j in ((86, 60), (218, 68)):
        p = points[j:j+8]
        offset = p.mean(0)-[104+c, 240]
        width = np.linalg.norm(p[4]-p[0])
        if not 32. <= width <= 90. or np.linalg.norm(offset) > 28.:
            continue
        shift = np.clip(offset*.65, [-11., -7.], [11., 7.])
        scale = np.clip((width+12.)/72., .78, 1.08)
        local = feather*(abs(u-c) < 56)
        mx += local*((u-c-shift[0])/scale-(u-c))
        my -= local*shift[1]
    out = pool.copy()
    for q in out:
        view = q[AREA]
        view[mask] = cv2.remap(view, mx, my, cv2.INTER_CUBIC)[mask]
    return out


def screen_candidates(pic, matrix, decode, calibration, detect, vectors):
    """Probe uncertain eye detail in recaptured inputs without assuming saturated pixels."""
    from portrait_native_grid_1213 import prepare, low_frequency_branch, limit_glare
    from portrait_carrier_1203 import byte, evaluate, tone, condition, alternative
    raw = cv2.warpAffine(pic, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
    view, cast = prepare(pic, matrix)
    soft, mask, soft_cast = low_frequency_branch(pic, matrix)
    if cast:
        anchor = tone(decode(soft), soft_cast)
    else:
        anchor = tone(decode(condition(raw)[0]), alternative(raw)[1]['cast'])
        if mask.any():
            anchor = limit_glare(anchor, tone(decode(soft), soft_cast), mask)
    pool = [anchor]
    # Retain all evidence outside the eyes. Condition the decoder on the same
    # facial context for all states, with partially visible input underneath.
    for state in STATES:
        seed = guide(anchor, *state)
        result = decode(byte(.62*seed.astype('f')+.38*view.astype('f')))
        pool.append(composite(anchor, result[AREA]))
    images = np.stack(pool)
    return images, evaluate(raw, images, calibration, detect, vectors)


def propose(obs, decode, clarity, detect):
    """Single saturated-crop entry point; no reference or donor input."""
    pool = candidates(obs, decode)
    ids, scores = select(obs, pool, clarity, detect)
    return pool[ids], dict(ids=ids, scores=scores)
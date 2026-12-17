"""Anchor sharp decoded alternatives to visible contours of one photograph."""
from itertools import combinations

import numpy as np

import portrait_shared_appearance as shared
from portrait_phase_detail import refine
from portrait_screen_hypotheses import _bytes, _check, blur


def anchor(raw, prior):
    """Replace illumination at observable scales and preserve inferred sharp edges."""
    _check(raw)
    _check(prior)
    registered = shared.register(raw, prior)
    source = raw.astype(np.float32)
    image = registered.astype(np.float32)
    # Transfer low-frequency color. Avoid bringing back the photographed grid.
    low = blur(source, 6.)
    base = blur(image, 6.)
    a = shared.luminance(low)-shared.luminance(blur(source, 17.))
    b = shared.luminance(base)-shared.luminance(blur(image, 17.))
    power, predicted = (blur(z*z, 9.) for z in (a, b))
    contrast = np.clip(np.sqrt((power+18.)/(predicted+18.)), .78, 1.35)
    support = np.clip(blur(a*b, 9.)/np.sqrt((power+6.)*(predicted+6.)), 0., 1.)
    fine = image-blur(image, 1.4)
    middle = image-base-fine
    residual = shared.luminance(blur(source, 2.3)-low)
    # Where polarity disagrees prefer measured contour over model contrast.
    blend = (.30+.63*support)[..., None]
    sharp = (.82+.42*support)[..., None]
    detail = contrast[..., None]*(blend*middle+sharp*fine)
    face = low+detail+((1.-blend)*residual[..., None])+.27*(base-low)
    # Underexposed faces frequently lose the eye sockets to clipped shadows.
    # Use a single, smooth exposure curve, never independently equalize eyes.
    level = np.median(shared.luminance(low)[206:389, 162:350])
    lift = np.clip((91.-level)/36., 0., 1.)
    if lift > 0.:
        opened = 255.*(np.clip(face, 0., 255.)/255.)**.69
        face = face+lift*(opened-face)
    yy, xx = np.indices(a.shape, dtype=np.float32)
    window = np.clip((1.52-np.hypot((xx-256.)/135., (yy-299.)/132.))/.45, 0., 1.)
    window = (window*window*(3.-2.*window))[..., None]
    return _bytes(source+(face-source)*window)


def pool(raw, proposals):
    _check(raw)
    if len(proposals) != 4:
        raise ValueError("Expected four full-crop decodes")
    for p in proposals:
        _check(p)
    # The conservative correction uses exactly the first untransformed decode.
    corrected = refine(raw, proposals[0])
    return {20: corrected, **{21+i: anchor(raw, p) for i, p in enumerate(proposals)}}


def measurements(raw, pics):
    _check(raw)
    records = {}
    for j, p in pics.items():
        m = shared.measure(raw, p)
        y = shared.luminance(p)
        region = np.s_[180:399, 134:376]
        m['noise'] = float((y-blur(y, .7))[region].std())
        # Compare at a coarser scale before camera fitting. Re-blurring alone
        # can make a sharp but unsupported rendering appear convincing.
        m['mid'] = min(shared.agreement(shared.band(raw, (2.5, 10.)), shared.band(p, (2.5, 10.))).values())
        records[j] = m
    return records


def eligible(j, m, median):
    """Test absolute and relative detail, so sharp, well exposed inputs are allowed."""
    if (not .95 <= m['pre_detail'] <= max(7.5, 1.45*median) or
            m['mean'] < .90 or m['min'] < .75 or m['correlation'] < .90 or m['mid'] < .60):
        return False
    if j == 20:
        # Absolute evidence matters when other views artificially amplify texture.
        sufficient = m['pre_detail'] >= min(.78*median, max(3., .65*median))
        return sufficient and m['noise'] <= .56*m['pre_detail']
    return m['pre_detail'] >= .70*median


def select(pics, records, infer):
    """Take the best compatible set. Test appearance *after* transfer and exposure."""
    import portrait_appearance_screen as screen
    from portrait_full_difference import compare

    if set(records) != set(pics) or set(pics) not in (set(range(20, 25)), set(range(20, 27))):
        raise ValueError('Expected five standard views with an optional pair of shadow views')
    median = float(np.median([records[i]['pre_detail'] for i in range(21, 25)]))
    allowed = [i for i in sorted(pics) if eligible(i, records[i], median)]
    rows = {i: (i, pics[i], records[i]) for i in allowed}
    different = screen.atlas.difference_test({i: pics[i] for i in allowed}, infer, {})
    distinct, dissent = compare({i: pics[i] for i in allowed})
    pairs = {(a, b) for a, b in combinations(allowed, 2)
             if len(screen._visible_subset([rows[a], rows[b]])) == 2 and ((a, b) in distinct or different(a, b))}

    def quality(i):
        m = records[i]
        return (m['mid']+.5*m['min']+m['correlation']+.07*min(1., m['pre_detail']/median)
                -.12*m['noise']/m['pre_detail']-.40*dissent[i]+.18*(i == 20)+.23*(i >= 25))

    for count in range(min(4, len(allowed)), 0, -1):
        valid = [g for g in combinations(allowed, count) if all(p in pairs for p in combinations(g, 2))]
        if valid:
            best = max(valid, key=lambda g: sum(quality(i) for i in g))
            return [rows[i] for i in sorted(best, key=quality, reverse=True)]
    return []

"""Single-observation facial detail constrained by local source contrast."""
from itertools import combinations

import cv2
import numpy as np

from portrait_spectral_source import render
from portrait_screen_amplitude import correct
from portrait_screen_alignment import align_screen, padded_transform
from portrait_screen_alternatives import (
    agreement, band, distance, luminance, register, supported,
)
from portrait_screen_hypotheses import _bytes, _check, blur, replay


def _window():
    y, x = np.indices((512, 512), dtype=np.float32)
    q = np.clip((1.32 - np.hypot((x-256)/136, (y-302)/127))/.42, 0., 1.)
    return q*q*(3.-2.*q)


def measure(raw, pic):
    parts = agreement(band(raw, (4., 16.)), band(pic, (4., 16.)))
    _, record = replay(raw, pic)
    local = band(pic, (.65, 2.2))[180:399, 134:376]
    record.update(local=parts, mean=float(np.mean(list(parts.values()))),
                  min=min(parts.values()), pre_detail=float(local.std()))
    return record


def separated(a, b):
    fine = list(distance(a[0], b[0]).values())
    broad = list(distance(a[1], b[1]).values())
    return max(fine) >= .18 and np.mean(fine) >= .08 and max(broad) >= .11


def select(records, distinct, required=()):
    """Maximum pairwise distinct set over the allowed proposals, then best support."""
    keys = sorted(records)
    if len(keys) > 8:
        raise ValueError("Too many proposals")

    def quality(group):
        return sum(records[k]['correlation'] + records[k]['min'] for k in group)
    for n in range(len(keys), 0, -1):
        valid = [g for g in combinations(keys, n) if set(required).issubset(g)
                 and all(distinct[p] for p in combinations(g, 2))]
        if valid:
            return max(valid, key=quality)
    return ()


def correction(base, faces):
    """Correct common shading and contour errors, preserving disagreement."""
    x = luminance(base)
    y = np.median(np.stack([luminance(face) for face in faces]), axis=0)
    xm, ym = blur(x, 12.), blur(y, 12.)
    a, b = blur(x, 2.) - xm, blur(y, 2.) - ym
    aa, bb, ab = (blur(v, 10.) for v in (a*a, b*b, a*b))
    slope = np.clip(ab/(bb+1.), .35, 1.5)
    support = np.clip(ab/np.sqrt((aa+4.)*(bb+4.)), 0., 1.)
    shade = np.clip(xm-ym, -28., 28.)*.30
    error = np.clip(.7 * support**2 * (a - slope*b), -20., 20.)
    return (_window() * (error + shade))[..., None]


# Ridge coefficients fitted to the 27 non-held training pairs by
# portrait_screen_amplitude.fit. No photo or reference is loaded at runtime.
_WEIGHTS = np.array([
    1.9503958302203674,
    0.0018699176632705433,
    -0.044139506846579205,
    0.035647044808890686,
    0.021030809647212358,
    -0.026094817685349176,
    -0.02207683758910551,
    0.08066059387175355,
    -0.1481196648388607,
    0.24824518837774104,
    0.6774163700933512,
    -0.09928033264011588,
    0.004008244088007043,
    0.05380387181429387,
    0.014686875595933475,
    0.002593350942170251,
    -0.04580102482191436,
    -0.09127301860429252,
    -0.05054238743677707,
    0.66377656816658,
    0.3256191006332154,
    0.5113988526343136,
    0.12851457744219102,
    -0.5604656826003183,
    -0.019951019975876942,
])


def _limit_grain(raw, base, grain, face, strength):
    """Use a conservative source estimate if amplification has magnified grain."""
    if grain >= 6. or strength <= 7.5:
        return base
    # Avoid suppressing strong, coherent edges with little pixel noise.
    if 3.*grain <= band(raw, (.65, 2.2))[face].std() or supported(measure(raw, base)):
        return base
    y = luminance(raw)
    low = blur(y, 2.5)
    delta = low - y + .2*(low - blur(y, 5.))
    candidate = _bytes(raw.astype(np.float32) + delta[..., None])
    if (band(candidate, (.65, 2.2))[face].std() >= 1.2
            and supported(measure(raw, candidate))):
        return candidate
    return base


def _guidance(raw):
    y = luminance(raw)
    face = np.s_[188:394, 148:366]
    grain = float((y-blur(y, .7))[face].std())
    base, _ = correct(raw, render(raw), _WEIGHTS)
    level = luminance(base)
    if grain < 2. and band(base, (2., 6.))[face].std() > band(raw, (2., 6.))[face].std():
        change = blur(level, 2.2) - blur(level, 7.5)
        base = _bytes(base.astype(np.float32) + (.15*change)[..., None])
    strength = band(base, (.65, 2.2))[face].std()
    base = _limit_grain(raw, base, grain, face, strength)
    # Severe screen texture and insufficient contrast make the filtered
    # image useful as a guide, but unsuitable as a separate clear result.
    usable = grain < 6. and strength >= 1.2
    return base, bool(usable)


def _family(raw, base, aligned, amount, delta, include_source):
    photos = {i: _bytes(v.astype(np.float32) + amount*delta) for i, v in aligned.items()}
    if include_source:
        photos[-1] = base
    records, signatures = {}, {}
    for i, pic in photos.items():
        rec = measure(raw, pic)
        if supported(rec):
            records[i] = rec
            signatures[i] = (band(pic, (1.4, 7.)), band(pic, (3.5, 11.)))
    tests = {(i, j): separated(signatures[i], signatures[j])
             for i, j in combinations(sorted(signatures), 2)}
    take = select(records, tests, (-1,) if -1 in records else ())
    return [(i, photos[i], records[i]) for i in take]


def propose(raw, views):
    """One filtered estimate when usable plus a maximal set of distinct views.

    Each view must be generated from raw. Use a common correction for the
    entire set. Never count changing its strength as another appearance.
    """
    _check(raw)
    if not 1 <= len(views) <= 4:
        raise ValueError("One to four predictions required")
    base, usable = _guidance(raw)
    contrast = [float(np.std(band(view, (1.4, 7.))[205:394, 155:363])) for view in views]
    typical = float(np.median(contrast))
    aligned = {i: register(raw, v) for i, v in enumerate(views)
               if .72*typical <= contrast[i] <= 1.6*typical and contrast[i] > .5}
    delta = correction(base, aligned.values()) if aligned else 0.

    def rank(group):
        return len(group), sum(r['correlation'] + r['min'] for _, _, r in group)

    families = [_family(raw, base, aligned, amount, delta, usable)
                for amount in ((1., 0.) if aligned else (0.,))]
    return max(families, key=rank)


def face_confirmed(crop, align):
    """Recheck an already aligned crop, never a generated face.

    A detector finding a different object far from the alignment centre
    or at an incompatible scale does not corroborate the original crop.
    """
    _check(crop)
    for side in (192, 256, 512):
        view = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
        try:
            _, info = align(view)
        except ValueError as exc:
            if not str(exc).startswith("No face could be aligned"):
                raise
            continue
        matrix = np.asarray(info['source_to_face'], dtype=np.float64)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError("Invalid detector transform")
        scale = np.linalg.norm(matrix[0, :2]) * side / 512
        center = matrix @ [side / 2, side / 2, 1.]
        if .8 <= scale <= 1.2 and np.linalg.norm(center - 256.) <= 48:
            return True
    return padded_transform(crop, align) is not None


def study(image, align, predict, *, localized=False):
    """Single photograph entry point for the local screen comparison report."""
    from portrait_recurrent_grid import generate
    from portrait_screen_sets import _picture
    crop, _ = align_screen(image, align, allow_closeup=True)
    if not face_confirmed(crop, align):
        return dict(raw=_picture(crop), rows=[], tested=0, unconfirmed=True, shared=True)
    return compose(crop, [view for _, view, _ in generate(crop, predict)], localized=localized)


def compose(crop, views, *, localized=False):
    from portrait_screen_sets import _picture
    import hashlib
    rows = []
    candidates = propose(crop, views)
    if localized:
        from portrait_conditional_features import expand
        candidates = expand(crop, candidates)
    for idx, pic, stats in candidates:
        blurred, scores = replay(crop, pic)
        rows.append(dict(route=[idx], region=stats.get('region'), photo=_picture(pic), replay=_picture(blurred),
                         digest=hashlib.sha256(pic.tobytes()).hexdigest(),
                         support=stats['local'], mean=stats['mean'], **scores))
    return dict(raw=_picture(crop), rows=rows, tested=len(views), shared=True)

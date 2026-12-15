"""Source-supported expression hypotheses for an aligned screen photograph.

Use the existing single-frame candidates as parents. All decisions here use
only the observation and its predictions, never a clear target.
"""
from itertools import combinations

import numpy as np

from portrait_regional_variants import _weights
from portrait_screen_alternatives import agreement, band, luminance, supported
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_shared_appearance import measure, separated


def signature(image):
    return band(image, (1.4, 7.)), band(image, (3.5, 11.))


def regions(base, prior):
    """Check the actual prior before adding any of the base's own detail."""
    coarse = agreement(band(base, (4., 16.)), band(prior, (4., 16.)))
    fine = agreement(band(base, (1.4, 7.)), band(prior, (1.4, 7.)))
    e, n, m = _weights()
    for region, mask, parts in (
        ('eyes', e, ('left', 'right')),
        ('mouth', m, ('mouth',)),
        ('lower', m+n, ('nose', 'mouth')),
        ('full', e+n+m, tuple(fine)),
    ):
        if all(coarse[k] >= .80 and fine[k] >= .50 for k in parts):
            yield region, mask


def residual(base, prior):
    """Preserve illumination and match local contrast before blending."""
    x, y = luminance(base), luminance(prior)
    a, b = x-blur(x, 14.), y-blur(y, 14.)
    ratio = np.sqrt((blur(a*a, 13.)+16.)/(blur(b*b, 13.)+16.))
    return b*np.clip(ratio, .55, 1.8) - a


def options(base, prior):
    source = base.astype(np.float32)
    direct = residual(base, prior)
    contour = blur(direct, 2.25)
    texture = direct-contour
    for region, mask in regions(base, prior):
        for amount in (.15, .45, .75):
            delta = mask * (contour + texture*amount)
            yield region, amount, _bytes(source+delta[..., None])


def _best_group(records, signs):
    if len(records) > 9:
        raise ValueError("Too many candidates")
    keys = sorted(records)
    distinct = {(i, j): separated(signs[i], signs[j]) for i, j in combinations(keys, 2)}

    def score(group):
        return sum(records[i]['min'] + records[i]['correlation'] for i in group)

    for n in range(len(keys), 0, -1):
        allowed = [g for g in combinations(keys, n) if -1 in g and
                   all(distinct[p] for p in combinations(g, 2))]
        if allowed:
            return max(allowed, key=score)
    return ()


def expand(raw, parents):
    """Keep the measured anchor. Allow at most one transfer per generated parent."""
    _check(raw)
    if not parents or parents[0][0] != -1:
        return parents
    if len(parents) > 5 or len({k for k, _, _ in parents}) != len(parents):
        raise ValueError("Unexpected parent list")
    original = {k: (pic, stats) for k, pic, stats in parents}
    signs = {k: signature(pic) for k, (pic, _) in original.items()}
    base = original[-1][0]
    for k, pic, _ in parents[1:]:
        if k not in range(4):
            raise ValueError("Invalid prediction index")
        best = None
        for region, amount, out in options(base, pic):
            sig = signature(out)
            if not separated(signs[-1], sig):
                continue
            stats = measure(raw, out)
            if not supported(stats):
                continue
            quality = stats['min'] + stats['correlation']
            if best is None or quality > best[0]:
                best = quality, out, dict(stats, region=region, amount=amount, parent=k), sig
        if best is not None:
            original[k+4] = best[1], best[2]
            signs[k+4] = best[3]
    if len(original) == len(parents):
        return parents
    keep = _best_group({k: pair[1] for k, pair in original.items()}, signs)
    return [(k, *original[k]) for k in keep]

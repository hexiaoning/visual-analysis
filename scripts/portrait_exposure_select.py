"""Select mutually distinct, supported temporal hypotheses without a reference."""
from itertools import combinations
import numpy as np

import portrait_appearance_screen as screen
import portrait_full_anchor as anchor
from portrait_full_difference import compare
import portrait_shared_appearance as shared
from portrait_screen_hypotheses import blur


def options(raw, residual, encode, decode):
    from portrait_exposure_transfer_detail import propose
    from portrait_exposure_states import render

    sharpened = propose(raw, residual, encode, decode)
    sequence = list(render(raw, residual, 1.5, 1.8))
    return {5: sequence[1], 6: sequence[2], **dict(enumerate(sharpened, 10))}


def inspect(raw, pics):
    """Check grid energy, original contours and retained detail after rendering."""
    if set(pics) != {5, 6, 10, 11, 12, 13}:
        raise ValueError('Expected two middle states and four detail views')
    records = anchor.measurements(raw, pics)
    y = shared.luminance(raw)
    region = np.s_[180:399, 134:376]
    high = float((y-blur(y, .7))[region].std())
    original = float(shared.band(raw, (.65, 2.2))[region].std())
    median = float(np.median([records[j]['pre_detail'] for j in range(10, 14)]))
    allowed = {}
    for i, s in records.items():
        # A display grid or sensor noise can be stronger than the face edges.
        if high > 4. or s['noise'] > .60*s['pre_detail']:
            continue
        if (s['mean'] < .90 or s['min'] < .75 or s['mid'] < .60 or s['correlation'] < .90
                or not max(.85, original*1.06, median*.68) <= s['pre_detail'] <= max(7.5, original*1.8)):
            continue
        allowed[i] = (i, pics[i], s)
    return allowed


def choose(raw, pics, infer, existing=()):
    """Retain existing views and only add distinct, non-duplicate alternatives."""
    if len(existing) > 4 or len({k for k, _, _ in existing}) != len(existing):
        raise ValueError('Invalid existing hypothesis set')
    if any(k in pics for k, _, _ in existing):
        raise ValueError('Overlapping proposal identifiers')
    if len(existing) == 4:
        return list(existing)
    allowed = inspect(raw, pics)
    if not allowed:
        return list(existing)
    images = {**{j: p for j, p, _ in existing}, **{i: row[1] for i, row in allowed.items()}}
    gap, _ = compare(images)
    landmark_test = screen.atlas.difference_test(images, infer, {})

    def distinct(a, b):
        pair = tuple(sorted((a[0], b[0])))
        return (len(screen._visible_subset([a, b])) == 2 and
                (pair in gap or landmark_test(*pair)))

    pool = [i for i in sorted(allowed) if all(distinct(allowed[i], p) for p in existing)]
    pairs = {(i, j) for i, j in combinations(pool, 2) if distinct(allowed[i], allowed[j])}
    median = np.median([s['pre_detail'] for _, _, s in allowed.values()])

    def score(i):
        s = allowed[i][2]
        return (s['mid']+.4*s['correlation']+.24*min(s['pre_detail']/median, 1.5)
                -.13*s['noise']/s['pre_detail']+.04*(i in (5, 6, 11, 12)))

    for count in range(min(len(pool), 4-len(existing)), 0, -1):
        choices = (g for g in combinations(pool, count) if all(p in pairs for p in combinations(g, 2)))
        best = max(choices, key=lambda g: sum(score(i) for i in g), default=None)
        if best:
            return [*existing, *(allowed[i] for i in sorted(best, key=score, reverse=True))]
    return list(existing)

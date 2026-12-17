"""Decode both ends of a predicted exposure independently to explore sharp alternatives."""
import numpy as np

import portrait_full_anchor as anchor
import portrait_full_shadows as shadows
from portrait_exposure_states import render
from portrait_generator_shapes import grid
from portrait_screen_hypotheses import blur, _bytes
from portrait_shared_appearance import luminance


def input_view(raw):
    # Use a separate screen-suppressed branch, retaining the unsmoothed base views.
    y = luminance(raw)
    if np.std((y-blur(y, .7))[180:399, 134:376]) > 4.:
        return _bytes(blur(np.float32(raw), 1.8))
    return raw


def endpoints(raw, residual, encode, decode):
    phases = list(render(raw, residual, 1.35, 2.0))
    neutral = grid((), (0., 0., 0.))
    dark = shadows.dark(raw)
    for i, p in enumerate((phases[0], phases[-1])):
        def mirror(x):
            return x[:, ::-1].copy() if i else x
        guide = next(shadows.exposures(p)) if dark else p
        view = decode((*encode(mirror(guide)), neutral))
        yield anchor.anchor(p, mirror(view))


def supplement(raw, residual, encode, decode, infer, existing):
    import portrait_appearance_screen as screen
    from portrait_full_difference import compare

    if len(existing) >= 4:
        return list(existing)
    proposed = dict(enumerate(endpoints(raw, residual, encode, decode), 30))
    records = anchor.measurements(raw, proposed)
    floor = .90*float(np.median([s['detail'] for _, _, s in existing])) if existing else 1.
    median = float(np.median([s['pre_detail'] for s in records.values()]))
    options = [j for j, m in records.items() if anchor.eligible(j, m, median)
               and m['detail'] >= floor and m['noise'] < .60*m['pre_detail']]
    if not options:
        return list(existing)
    images = {**{j: p for j, p, _ in existing}, **proposed}
    pairs, _ = compare(images)
    changed = screen.atlas.difference_test(images, infer, {})
    result = list(existing)
    for j in sorted(options, key=lambda i: records[i]['mid']+records[i]['correlation'], reverse=True):
        item = (j, proposed[j], records[j])
        if (len(screen._visible_subset([*result, item])) == len(result)+1
                and all(tuple(sorted((i, j))) in pairs or changed(i, j) for i, _, _ in result)):
            result.append(item)
            if len(result) == 4:
                break
    return result

"""Limit vertical stretching of the iris during eyelid deformation."""
import math

import numpy as np

from portrait_preserve_candidates import expand
from portrait_shape_atlas import SCALES


def strain(eye_height, motion):
    """Approximate log stretch at the center of the atlas's linear eyelid field."""
    delta = np.asarray(motion, dtype=float)
    if (not math.isfinite(eye_height) or delta.shape != (6,)
            or not np.isfinite(delta).all()):
        raise ValueError('Expected an eye height and six finite control displacements')
    # In the central region, the stationary velocity is delta_y * y/(2h).
    # Exponentiation therefore scales a vertical diameter by exp(delta_y/(2h)).
    return float(delta[0]*SCALES[0]/(2.*max(5., .56*eye_height)))


def protect(graph, eye_height, plans, *, max_ratio=1.25):
    """Retain the baseline and only add mutually distinct low-strain proposals."""
    if not 1. <= max_ratio <= 2. or len(plans) != 8 or len(graph['diagnostics']) != 13:
        raise ValueError('Expected a 5+8 pool and a stretch limit between one and two')
    values = [strain(eye_height, p['motion']) for p in plans]
    blocked = [i+5 for i, x in enumerate(values) if abs(x) > math.log(max_ratio)]
    checks = [dict(d) for d in graph['diagnostics']]
    for i in blocked:
        checks[i]['eligible'] = False
    ids = expand(dict(graph, diagnostics=checks), original_count=5)
    return dict(ids=ids, blocked=blocked, log_stretch=values, max_ratio=max_ratio)


def predict(raw, bank, upsample, decode, model, infer):
    import portrait_geometry_residuals as geometry
    from portrait_shape_statistics import measurements, locate

    parents = list(geometry.aperture.predict(raw, bank, upsample, decode))
    height = measurements(locate(parents[0], infer))[0]
    variants, plans = zip(*geometry.variants(raw, parents, model, infer))
    pics = parents+list(variants)
    graph = geometry.select(pics, model, infer)
    ids = protect(graph, height, plans)['ids']
    return [(geometry.LABELS[i], pics[i]) for i in ids]

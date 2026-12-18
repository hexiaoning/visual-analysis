"""Allow substitution when a geometry proposal conflicts with an older decode."""
from itertools import combinations

import numpy as np

from portrait_eye_strain import protect
import portrait_geometry_residuals as geometry
from portrait_shape_atlas import SCALES


def shortlist(graph, parents, plans, model, *, equal=False):
    """Apply the same posterior loss to the bounded-strain feasible sets."""
    _, support = geometry.distribution(parents, model)
    checked = protect(graph, parents[0][0], plans)
    profiles = np.concatenate([np.asarray(parents)/SCALES,
                               np.array([plan['actual'] for plan in plans])])
    if profiles.shape != (13, 6) or not np.isfinite(profiles).all():
        raise ValueError('Invalid post-projection measurements')
    pool = [i for i, rec in enumerate(graph['diagnostics'])
            if rec['eligible'] and i not in checked['blocked']]
    error = geometry._distance(support, profiles)
    dist = np.asarray(graph['distances'])
    edges = np.asarray(graph['edges'])

    def cost(ids):
        posterior = geometry._loss(error[:, ids].min(1))
        spread = dist[:, ids].min(1)
        return (float(posterior+.20*spread[:5].mean()+.10*spread[pool].mean()), len(ids), ids)

    sizes = [len(graph['old'])] if equal else range(1, min(5, len(pool))+1)
    sets = (ids for size in sizes for ids in combinations(pool, size)
            if all(edges[i, j] for i, j in combinations(ids, 2)))
    return list(min(sets, key=cost))


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(geometry.aperture.predict(raw, bank, upsample, decode))
    states = [geometry.stats.measurements(geometry.stats.locate(p, infer)) for p in parents]
    variants, plans = zip(*geometry.variants(raw, parents, model, infer))
    pics = parents+list(variants)
    graph = geometry.select(pics, model, infer)
    ids = shortlist(graph, states, plans, model)
    return [(geometry.LABELS[i], pics[i]) for i in ids]

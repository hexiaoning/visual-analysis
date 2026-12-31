"""Evaluate fixed single-image candidate sets without picking from reference scores."""
import numpy as np

from portrait_detail_gate import joint_hits
from portrait_pair_funnel import funnel


def evaluate(record, selected, pairs, different):
    g, s = (np.asarray(record[key], dtype=float) for key in ('g', 's'))
    if (g.ndim != 3 or g.shape[:2] != (9, 4) or s.shape != g.shape
            or not np.isfinite(g).all() or not np.isfinite(s).all()):
        raise ValueError("Expected finite scores across nine offsets and four views")
    ids = list(selected)
    if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < g.shape[2] for i in ids):
        raise ValueError("Invalid or repeated selection")
    appearance = ((g >= .55) & (s >= .40)).all(0).T
    matches = joint_hits(appearance, record['scores'], record['energy'])
    if len(matches) != g.shape[2]:
        raise ValueError("Missing detail measurements")
    eligible = []
    for a, b in pairs:
        result = funnel(g, s, record['scores'], record['energy'], a, b)
        eligible.append([(i, j) for i, j in result['accepted'] if different(i, j)])
    return dict(hits=matches.tolist(), appearance=appearance.tolist(),
                picked=matches[ids].any(0).tolist(),
                upper=matches.any(0).tolist(),
                eligible=sum(bool(x) for x in eligible),
                dual=sum(any(i in ids and j in ids for i, j in x) for x in eligible))

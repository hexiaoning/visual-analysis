"""Compare multi-region appearance, including edges that do not move landmarks."""
from itertools import combinations

import numpy as np
import portrait_shared_appearance as shared


def substantial(fine, broad):
    """Require contrast-normalized changes in multiple regions at both scales."""
    if fine.keys() != broad.keys() or len(fine) != 4:
        raise ValueError("Expected paired eye, nose and mouth measurements")
    return sum(fine[k] >= .35 and broad[k] >= .13 for k in fine) >= 2


def compare(pics):
    fine = {k: shared.band(p, (.8, 4.)) for k, p in pics.items()}
    broad = {k: shared.band(p, (1.6, 7.)) for k, p in pics.items()}
    pairs, values = set(), {k: [] for k in pics}
    for i, j in combinations(sorted(pics), 2):
        f = shared.distance(fine[i], fine[j])
        b = shared.distance(broad[i], broad[j])
        if substantial(f, b):
            pairs.add((i, j))
        cost = max(f.values())+.5*max(b.values())
        values[i].append(cost)
        values[j].append(cost)
    return pairs, {j: float(np.median(row)) if row else 0. for j, row in values.items()}

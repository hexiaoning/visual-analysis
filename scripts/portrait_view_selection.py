"""Choose at most one original or eye-protected rendering per proposal."""
from functools import lru_cache
from itertools import product

import numpy as np

import portrait_binocular_support as eyes
import portrait_feature_patterns as patterns
import portrait_repeatable_motion as motion


def paired_indices(errors, different):
    """Preserve the anchor, then maximize count, protected count and replay fit."""
    loss = np.asarray(errors, dtype=np.float64)
    if loss.shape != (17,) or not np.isfinite(loss).all() or loss.min() < 0:
        raise ValueError("Expected one anchor and eight pairs of valid replay errors")

    @lru_cache(maxsize=None)
    def compatible(a, b):
        return different(a, b)

    options = []
    for j in range(1, 9):
        valid = [i for i in (j, j+8)
                 if loss[i]**2 <= 2*loss[0]**2 and compatible(i, 0)]
        options.append([None, *valid])
    best, score = (), (0, 0, 0.)
    for choices in product(*options):
        ids = tuple(sorted(i for i in choices if i is not None))
        if len(ids) < len(best):
            continue
        key = (len(ids), sum(i > 8 for i in ids), -sum(loss[i] for i in ids))
        if key > score and all(compatible(a, b) for k, a in enumerate(ids) for b in ids[k+1:]):
            best, score = ids, key
    return (0, *best)


def select(raw, center, cost, variants):
    """Do not consume two places for alternate finishes of the same hypothesis."""
    variants = list(variants)
    protected = list(eyes.render(raw, center, variants))
    pool = [(center, cost), *variants, *protected]
    pictures, errors = zip(*pool)
    different = patterns.supplement(pictures, motion.signatures(pictures))
    return [(j, *pool[j]) for j in paired_indices(errors, different)]

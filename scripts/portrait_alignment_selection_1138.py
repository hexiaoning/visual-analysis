"""Prefer a measured correction to random displacements for near duplicates."""
import numpy as np
from portrait_exposure_replay_1038 import choose


def choose_aligned(report):
    rows = report['rows']
    if len(rows) != 7:
        raise ValueError('expected original, aligned, refined and four probes')
    scores = []
    for row in rows:
        values = [row[k] for k in ('detector', 'eye', 'train')]
        valid = (row['clear'] and np.isfinite(values).all() and values[0] >= .32
                 and min(values[1:]) >= .55)
        scores.append(.5*(values[1]+values[2]) if valid else None)
    baseline = choose(scores, report['links'])
    if not baseline or scores[1] is None or 1 in baseline:
        return baseline
    neighbors = {j if i == 1 else i for i, j in report['links'] if 1 in (i, j)}
    rest = choose([v if j in neighbors else None for j, v in enumerate(scores)],
                  report['links'])
    proposed = [1, *rest]
    if (len(proposed) == len(baseline)
            and sum(scores[j] for j in proposed) >= sum(scores[j] for j in baseline)-.008):
        return proposed
    return baseline
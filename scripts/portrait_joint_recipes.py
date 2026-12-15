"""Revisit the first local composition after choosing its companion."""
from itertools import product

import numpy as np

import portrait_joint_heads as joint
import portrait_posterior_cover as cover
import portrait_region_cover as regions


def refine(zones, eligible):
    """Exchange either recipe for a strictly better one, keeping the other fixed."""
    selected = regions.recipes(zones, eligible)
    if len(selected) < 2:
        return selected
    candidates = [key for key in product(eligible, repeat=3) if len(set(key)) > 1]
    scores = np.stack([(zones[0, :, a]+zones[1, :, b]+zones[2, :, c])/3.
                       for a, b, c in candidates])
    goal = zones[:, :, eligible].max(axis=2).mean(axis=0)
    center = zones[:, :, 0].mean(axis=0)
    positions = [candidates.index(key) for key in selected]
    tail = max(1, len(goal)//10)
    for _ in range(4):
        changed = False
        for i in range(2):
            other = positions[1-i]
            best = np.maximum(center, scores[other])
            missed = goal-np.maximum(scores, best)
            cost = .5*(missed.mean(axis=1)+np.partition(missed, -tail, axis=1)[:, -tail:].mean(axis=1))
            cost[other] = np.inf
            winner = int(np.argmin(cost))
            if cost[winner]+1.e-7 < cost[positions[i]]:
                positions[i] = winner
                changed = True
        if not changed:
            break
    return [candidates[i] for i in positions]


def propose(raw, preview, pictures, errors, model):
    side = joint._side(raw)
    if (len(pictures) != len(errors) or not 1 <= len(pictures) <= 10
            or not all(np.isfinite(v) and v >= 0. for v in errors)
            or not joint.BlockMeanCamera(128//side).contains(raw, preview)):
        raise ValueError("Expected one consistent preview and up to ten finite errors")
    eligible = [i for i, err in enumerate(errors) if err**2 <= 2.*errors[0]**2]
    prediction = cover.responses(preview, pictures, model)
    specs = refine(regions._separate(prediction, side), eligible)
    return [(spec, regions.compose(raw, pictures, spec)) for spec in specs]

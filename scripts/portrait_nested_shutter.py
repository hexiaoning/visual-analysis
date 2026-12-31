"""Resolve nested exposure predictions from a single observation."""
from itertools import product

import cv2
import numpy as np

import portrait_exposure_states as exposure


def orient_children(fields):
    """Select a time direction per parent using only adjacent boundary costs."""
    if fields.shape != (4, 4, 192, 192) or not np.isfinite(fields).all():
        raise ValueError("Expected four groups of four finite luma frames")
    edges = fields[:, (0, -1), 44:160:2, 34:158:2].astype(np.float64)
    costs = np.mean((edges[:-1, ::-1, None]-edges[1:, None])**2, axis=(3, 4))
    def cost(bits):
        return sum(costs[i, bits[i], bits[i+1]] for i in range(3))
    best = min(product((0, 1), repeat=4), key=cost)
    return np.stack([x[::-1] if flip else x for x, flip in zip(fields, best)])


def trajectories(parents, model):
    """Predict four substeps per parent, then sample central and outer phases."""
    if len(parents) != 4 or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                                for p in parents):
        raise ValueError("Expected four BGR8 parent frames")
    y = np.stack([cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f'),
                             (192, 192), interpolation=cv2.INTER_AREA) for p in parents])
    refinement = np.stack([exposure.states(p, model) for p in parents])
    residual = orient_children(y[:, None]+refinement)-y[:, None]
    mid = residual.mean(1)
    # Use a shared stable residual for each parent and vary the shutter phase.
    for phases in (None, (0, 0, 3, 3), (3, 3, 0, 0)):
        result = []
        for i, p in enumerate(parents):
            correction = mid[i] if phases is None else residual[i, phases[i]]
            delta = cv2.resize(correction, (512, 512), interpolation=cv2.INTER_CUBIC)
            result.append(np.clip(np.rint(p+np.clip(delta, -48., 48.)[..., None]),
                                  0., 255.).astype(np.uint8))
        yield result
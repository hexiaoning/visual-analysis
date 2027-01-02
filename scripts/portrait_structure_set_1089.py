"""Supervise all six within-exposure differences under one frame assignment."""
from itertools import permutations

import torch
from torch.nn import functional as F

from portrait_local_spectrum_1088 import smooth, agreement


def structure(x):
    """Signed coarse edge vectors and band contrast on the same interior grid."""
    y = F.avg_pool2d(x, 4, 4)
    low = smooth(y, 3)
    dx = low[..., 2:-2, 3:-1]-low[..., 2:-2, 1:-3]
    dy = low[..., 3:-1, 2:-2]-low[..., 1:-3, 2:-2]
    band = (y-low)[..., 2:-2, 2:-2]
    return torch.cat([a.flatten(2) for a in (dx, dy, 2*band)], dim=-1)


def relations(x):
    """Return pairwise RMS edge changes and the deviations from their mean."""
    z = structure(x)
    d = z[:, :, None]-z[:, None]
    return (d.square().mean(-1)+1.e-5).sqrt(), z-z.mean(1, keepdim=True)


def structure_loss(pred, truth):
    if pred.shape != truth.shape or pred.ndim != 4 or pred.shape[1] != 4 or min(pred.shape[2:]) < 32:
        raise ValueError("expected four matched luminance maps per example")
    def bands(z):
        a, b = smooth(z, 3), smooth(z, 7)
        return z-a, a-b, b
    score = sum(w*agreement(a, b) for a, b, w in
                zip(bands(pred), bands(truth), (.35, .4, .25)))
    dist, p = relations(pred)
    target, q = relations(truth)
    # A weak edge signal must not attract a large, artificial excursion.
    norm = p.square().mean(-1)[:, :, None]+q.square().mean(-1)[:, None]
    residual = (norm-2*(p@q.transpose(1, 2))/p.shape[-1])/(norm+.005)
    order = torch.tensor(list(permutations(range(4))), device=pred.device)
    idx = torch.arange(4, device=pred.device)
    cost = (1-score+.25*residual)[:, idx, order].mean(-1)
    ref = target[:, order[:, :, None], order[:, None, :]]
    shape = ((dist[:, None]-ref).abs()/(ref+.08)).mean((-2, -1))
    best = (cost+.65*shape).min(1).values
    consistency = (pred.mean(1)-truth.mean(1)).abs().mean()
    return best.mean()+.15*consistency
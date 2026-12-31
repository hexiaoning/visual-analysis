"""Minimize the distance from each possible reference to its closest hypothesis."""
import torch
from torch import nn
from torch.nn import functional as F
from portrait_burst_luma import Burst
from portrait_band_loss import _metric


class Alternatives(Burst):
    def __init__(self):
        super().__init__()
        self.end = nn.Conv2d(24, 36, 3, padding=1)

    def initialize(self, weights):
        """Reuse an exposure model and start with signed temporal variations."""
        basis = torch.tensor([
            [1., 0., 0., 0., 0.],
            [0., 1., -.75, .5, -.125],
            [0., 1., -.25, -.5, .375],
            [0., 1., .25, -.5, -.375],
            [0., 1., .75, .5, .125],
            [1., 0., 0., .75, .5],
            [1., 0., 0., -.75, -.5],
            [1., 0., 0., .5, -.75],
            [1., 0., 0., -.5, .75],
        ])
        state = dict(weights)
        for name in ('end.weight', 'end.bias'):
            w = weights[name]
            state[name] = (basis.to(w) @ w.reshape(5, -1)).reshape(36, *w.shape[1:])
        self.load_state_dict(state)


def coverage_loss(output, truth):
    if (output.ndim != 4 or output.shape[1] != 9 or min(output.shape[-2:]) < 24
            or output[:, 1:5].shape != truth.shape):
        raise ValueError("Need nine hypotheses and four registered targets")
    stack = torch.cat((output, truth), 1)
    previous = stack
    cost = 0.
    for width in (3, 7, 13):
        smooth = F.avg_pool2d(stack, width, stride=1, padding=width//2)
        band = previous-smooth
        cost = cost+_metric(band[:, :9], band[:, 9:])
        previous = smooth
    nearest = cost.amin(1)
    # Cover hard views, discourage unsupported proposals and preserve tone.
    dc = stack[..., 7:-7, 7:-7].mean((-1, -2))
    tone = (dc[:, :9]-dc[:, 9:].mean(1, keepdim=True)).abs().mean()/32.
    return (.65*nearest.mean()+.35*nearest.amax(1).mean()
            +.15*cost.amin(2).mean()+.20*cost[:, 0].mean()+tone)

"""Compact luma network for a time-unordered single-exposure inverse problem."""
import torch
from torch import nn
from torch.nn import functional as F


class Burst(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(8, 24, 3, padding=1)
        self.body = nn.ModuleList(nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=d, dilation=d), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=1)) for d in (1, 2, 3, 1))
        self.end = nn.Conv2d(24, 20, 3, padding=1)

    def forward(self, x):
        # Input is a single unaligned luminance image in byte units.
        y = (x-128.)/32.
        base = F.avg_pool2d(y, 15, stride=1, padding=7, count_include_pad=False)
        h = self.start(F.pixel_unshuffle(torch.cat((y-base, y*.1), 1), 2))
        for block in self.body:
            h = h+.5*block(h)
        return x+32*F.pixel_shuffle(self.end(h), 2)


def _cost(delta):
    abs_error = torch.sqrt(delta.square()+.003)
    return abs_error.mean((1, 2, 3))


def exposure_loss(output, targets):
    """Use one temporal sign per crop, plus multiscale order statistics."""
    if output.shape[1] != 5 or targets.shape != output[:, 1:].shape:
        raise ValueError("Expected a midpoint, four proposals and four targets")
    out, truth = output[..., 6:-6, 6:-6]/32., targets[..., 6:-6, 6:-6]/32.
    states = out[:, 1:]
    target = truth.mean(1, keepdim=True)
    center = _cost(out[:, :1]-target)
    errors = []
    for candidate in (truth, truth.flip(1)):
        delta = states-candidate
        errors.append(_cost(delta)+.5*_cost(delta.diff(dim=2))+.5*_cost(delta.diff(dim=3)))
    joint = torch.minimum(*errors)
    order = 0.
    for size in (1, 4):
        def ordered(y):
            if size > 1:
                y = F.avg_pool2d(y, size)
            return torch.sort(y, 1).values
        order = order+_cost(ordered(states)-ordered(truth))
    return (joint+.5*order+center+.3*_cost(states.mean(1, keepdim=True)-target)).mean()

def texture_loss(output, targets):
    """Match patch-wise distributions of signed gradients across four times."""
    def bands(x):
        x = x[..., 6:-6, 6:-6]/16.
        dx, dy = x.diff(dim=2)[..., :-1], x.diff(dim=3)[:, :, :-1]
        return torch.cat((dx, dy, .7*(dx+dy), .7*(dx-dy)), 0)

    def pooled(v):
        return F.avg_pool2d(v, 8, 6)
    a, b = bands(output[:, 1:]), bands(targets)
    def sorted_values(x):
        return x.sort(dim=1).values
    spread = F.smooth_l1_loss(sorted_values(a), sorted_values(b), beta=.08)
    contrast = F.l1_loss(sorted_values(pooled(a.abs())), sorted_values(pooled(b.abs())))
    movement = F.l1_loss(pooled(a.std(1, keepdim=True)), pooled(b.std(1, keepdim=True)))
    return exposure_loss(output, targets) + spread + 2*contrast + 2*movement

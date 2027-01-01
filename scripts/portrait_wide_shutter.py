"""Spatially varying inverse filters for single-image multi-view reconstruction."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_band_loss import _metric


class WideShutter(nn.Module):
    """Share 12 spatial filters across five estimates, with local mixing weights."""

    def __init__(self):
        super().__init__()
        self.wide = nn.Conv2d(1, 8, 9, dilation=3, bias=False)
        self.fine = nn.Conv2d(1, 4, 5, bias=False)
        self.context = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(24, 60, 1))
        self.base = nn.Parameter(torch.randn(5, 12)*.045)

    @staticmethod
    def responses(x, layer, pad):
        w = layer.weight
        w = w-w.mean((2, 3), keepdim=True)
        return F.conv2d(F.pad(x, (pad,)*4, mode='reflect'), w, dilation=layer.dilation)

    def forward(self, x):
        z = (x-128.)/32.
        signals = torch.cat((self.responses(z, self.wide, 12),
                             self.responses(z, self.fine, 2)), 1)
        gains = self.context(F.avg_pool2d(signals.abs(), 4, 4))
        gains = F.interpolate(gains, scale_factor=4., mode='bilinear', align_corners=False)
        gains = self.base[None, :, :, None, None] + .25*torch.tanh(gains.reshape(x.shape[0], 5, 12, *x.shape[2:]))
        return x+32.*(signals.unsqueeze(1)*gains).sum(2)


def loss(pred, truth):
    """Retain a common estimate and encourage coverage of hard exposure views."""
    if pred.shape[1] != 5 or pred[:, 1:].shape != truth.shape:
        raise ValueError("Need five estimates and four exposures")
    prev = torch.cat((pred, truth), 1)
    cost = 0.
    for size in (3, 7, 13):
        low = F.avg_pool2d(prev, size, 1, size//2)
        band = (prev-low)[..., 6:-6, 6:-6]
        cost = cost + _metric(band[:, :5], band[:, 5:])
        prev = low
    nearest = cost.amin(1)
    dc = (pred-truth.mean(1, keepdim=True))[..., 12:-12, 12:-12].abs().mean()
    return (.6*nearest.mean()+.4*nearest.amax(1).mean()+.25*cost[:, 0].mean()
            +.1*cost.amin(2).mean()+dc/48.)

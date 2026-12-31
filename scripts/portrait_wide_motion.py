"""Single-exposure luma states with a separate long-range context path."""
import torch
from torch import nn
from torch.nn import functional as F


class WideMotion(nn.Module):
    """Keep fine residuals at half scale and model long blur at quarter scale."""

    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(8, 16, 3, padding=1)
        self.reduce = nn.Conv2d(64, 32, 1)
        self.context = nn.ModuleList(nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.LeakyReLU(.1),
            nn.Conv2d(32, 32, 3, padding=1)) for d in (1, 2, 3, 1))
        self.expand = nn.Conv2d(32, 64, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(32, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 20, 3, padding=1))

    def forward(self, x):
        y = (x-128.)/32.
        base = F.avg_pool2d(y, 15, stride=1, padding=7, count_include_pad=False)
        fine = self.start(F.pixel_unshuffle(torch.cat((y-base, y*.1), 1), 2))
        h = self.reduce(F.pixel_unshuffle(fine, 2))
        for block in self.context:
            h = h+.5*block(h)
        context = F.pixel_shuffle(self.expand(h), 2)
        residual = self.detail(torch.cat((fine, context), 1))
        return x+32*F.pixel_shuffle(residual, 2)

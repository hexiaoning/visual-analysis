"""Research-only training model for one symmetric shutter hypothesis."""
from torch import nn
from torch.nn import functional as F


class TapInverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Conv2d(28, 24, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(24, 24, 3, dilation=d, padding=d),
            nn.LeakyReLU(.1), nn.Conv2d(24, 24, 3, padding=1))
            for d in (1, 2, 1))
        self.exit = nn.Conv2d(24, 4, 3, padding=1)

    def forward(self, x):
        y = self.entry(F.pixel_unshuffle(x[:, 1:]/24., 2))
        for block in self.blocks:
            y = y + .5*block(y)
        return x[:, :1]+24.*F.pixel_shuffle(self.exit(y), 2)

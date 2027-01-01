"""Generate five luminance proposals from the four sampling phases of one crop."""
import torch
from torch import nn
from torch.nn import functional as F


class PhaseDecoder(nn.Module):
    """Mix signed local contrasts across scales, then synthesize full-size details."""

    def __init__(self):
        super().__init__()
        self.entry = nn.Conv2d(8, 24, 3, padding=1, bias=False)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(24, 24, 3, padding=d, dilation=d, bias=False),
                          nn.SiLU(), nn.Conv2d(24, 24, 1, bias=False))
            for d in (1, 2, 4, 1)])
        self.expand = nn.Conv2d(24, 32, 3, padding=1, bias=False)
        self.decode = nn.Sequential(
            nn.Conv2d(8, 12, 3, padding=1, bias=False), nn.SiLU(),
            nn.Conv2d(12, 5, 3, padding=1, bias=False))

    def forward(self, x):
        if not torch.jit.is_tracing() and (
                x.ndim != 4 or x.shape[1] != 1 or min(x.shape[-2:]) < 16
                or x.shape[-2] % 2 or x.shape[-1] % 2):
            raise ValueError("Expected single-channel crops with even sides >= 16")
        smooth = F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        coarse = F.avg_pool2d(smooth, 11, 1, 5, count_include_pad=False)
        bands = torch.cat(((x-smooth)/8., (smooth-coarse)/16.), 1)
        z = self.entry(F.pixel_unshuffle(bands, 2))
        for step in self.blocks:
            z = z+step(z)
        features = F.pixel_shuffle(self.expand(z), 2)
        delta = self.decode(features)
        return x + 64.*torch.tanh(delta*.25)

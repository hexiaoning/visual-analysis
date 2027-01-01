"""Learn a deterministic centre and competing subpixel portrait hypotheses."""
import torch
from torch import nn
from torch.nn import functional as F


def residual_blocks(width):
    return nn.Sequential(nn.Conv2d(width, width, 3, padding=1),
                         nn.LeakyReLU(.15), nn.Conv2d(width, width, 3, padding=1))


class Subpixel(nn.Module):
    def __init__(self, width=32, modes=4):
        super().__init__()
        self.stem = nn.Conv2d(4, width, 3, padding=1)
        self.blocks = nn.ModuleList(residual_blocks(width) for _ in range(4))
        self.end = nn.Sequential(nn.Conv2d(width, width, 3, padding=1),
                                 nn.LeakyReLU(.15), nn.Conv2d(width, 16*(1+modes), 3, padding=1),
                                 nn.PixelShuffle(4))

    def forward(self, x, coarse):
        if x.ndim != 4 or x.shape[1:] != (1, 32, 32):
            raise ValueError("Expected 32x32 normalized camera codes")
        axis = torch.linspace(-1., 1., 32, device=x.device, dtype=x.dtype)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), 0)
        features = [x, coords.expand(len(x), -1, -1, -1), torch.full_like(x, float(coarse))]
        h = self.stem(torch.cat(features, 1))
        for b in self.blocks:
            h = h+.35*b(h)
        a = self.end(h)
        # Mode deltas are centred, so additional heads cannot shift the mean.
        center = a[:, :1]
        d = a[:, 1:]
        residual = torch.cat([center, center+d-d.mean(1, keepdim=True)], 1)
        estimate = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
        estimate = estimate+.25*residual
        scale = 8 if coarse else 4
        obs = F.avg_pool2d(x, 2) if coarse else x
        mismatch = obs-F.avg_pool2d(estimate, scale)
        return estimate+F.interpolate(mismatch, scale_factor=scale, mode="nearest")


def training_loss(prediction, target, diversity):
    """Use the best branch in each 8x8 patch, with shared supervision on all heads."""
    if prediction.shape[1] < 2 or target.shape != prediction[:, :1].shape:
        raise ValueError("Expected centre, alternatives, and a single image target")
    err = prediction-target
    dy = F.pad(err.diff(dim=2), (0, 0, 0, 1))
    dx = F.pad(err.diff(dim=3), (0, 1, 0, 0))
    cost = F.avg_pool2d(err.abs()+.85*(dx.abs()+dy.abs()), 8)
    center = cost[:, :1].mean()
    modes = cost[:, 1:]
    best = modes.min(1).values.mean()
    return center+(1.-diversity)*modes.mean()+diversity*best

"""Direct full-resolution local luminance predictions with unordered supervision."""
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F


def smooth(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k//2, count_include_pad=False)


class LocalSpectrum(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=d, dilation=d), nn.SiLU(),
            nn.Conv2d(16, 16, 1)) for d in (1, 2, 4, 8, 4, 2, 1))
        self.head = nn.Conv2d(16, 4, 3, padding=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("expected a single luminance plane")
        low = smooth(x, 7)
        h = self.stem(torch.cat([x/4, x-low, 3*(x-smooth(x, 3))], dim=1))
        for layer in self.blocks:
            h = h+layer(h)
        return x+1.5*torch.tanh(self.head(h))


def agreement(x, y):
    a, b = (v[..., 6:-6, 6:-6].flatten(2) for v in (x, y))
    norm = a.square().sum(2).unsqueeze(2)+b.square().sum(2).unsqueeze(1)
    return (2*(a@b.transpose(1, 2))+.02)/(norm+.02)


def local_loss(pred, truth):
    """Share an assignment across frequency bands, preserving local contrast."""
    if pred.shape != truth.shape or pred.shape[1] != 4 or min(pred.shape[-2:]) < 20:
        raise ValueError("expected four full-resolution patches")
    def bands(z):
        a, b = smooth(z, 3), smooth(z, 7)
        return z-a, a-b, b
    p, t = bands(pred), bands(truth)
    scores = sum(w*agreement(a, b) for a, b, w in zip(p, t, (.35, .4, .25)))
    orders = torch.tensor(list(permutations(range(4))), device=pred.device)
    best = scores[:, torch.arange(4, device=pred.device), orders].mean(-1).max(1).values
    def spread(z):
        return (z.var(1, unbiased=False)+.0001).sqrt()
    excursion = (spread(pred)-spread(truth)).abs().mean()
    return 1-best.mean()+.25*excursion+.15*(pred.mean(1)-truth.mean(1)).abs().mean()
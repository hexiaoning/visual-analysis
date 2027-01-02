"""Predict an unordered set of four relative deformations and appearance changes."""
from itertools import permutations
import torch
from torch import nn
from torch.nn import functional as F


class MotionSet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2), nn.SiLU(),
                                  nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU())
        self.body = nn.ModuleList([nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1)) for d in (1, 2, 4, 1)])
        self.out = nn.Conv2d(32, 12, 3, padding=1)

    def forward(self, image):
        if image.shape[1:] != (1, 128, 128):
            raise ValueError("expected 128px grayscale")
        y = (image-128)/64
        parts = [y]+[3*(y-F.avg_pool2d(y, k, 1, k//2, count_include_pad=False))
                     for k in (3, 11)]
        h = self.stem(torch.cat(parts, 1))
        for block in self.body:
            h = h+block(h)
        fields = self.out(h).reshape(-1, 4, 3, 32, 32)
        fields = 2*torch.tanh(fields*.5)
        return fields-fields.mean(1, keepdim=True)


def set_loss(pred, target, weight):
    """One assignment per face, invariant to all 24 reference orderings."""
    if pred.shape != target.shape or pred.shape[1:] != (4, 3, 32, 32):
        raise ValueError("expected four displacement and brightness predictions")
    delta = pred[:, :, None]-target[:, None]
    costs = ((delta.square()+.0025).sqrt()*weight[:, None, None]).mean((3, 4, 5))
    orders = torch.tensor(list(permutations(range(4))), device=pred.device)
    loss = costs[:, torch.arange(4, device=pred.device), orders].mean(-1).min(1).values
    def spread(x):
        return (x.square().mean(1)+.001).sqrt()
    scale = (weight*(spread(pred)-spread(target)).abs()).mean()
    return loss.mean()+.45*scale
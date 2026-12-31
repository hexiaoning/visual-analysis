"""Training-only patch critic for the single-image temporal generator."""
import torch
from torch import nn
from torch.nn import functional as F


def bands(x):
    """Suppress absolute brightness and discard all edges affected by padding."""
    if x.ndim != 4 or x.shape[1] != 1 or min(x.shape[2:]) < 40:
        raise ValueError("Expected single channel patches at least 40 pixels wide")
    fine = F.avg_pool2d(x, 3, stride=1, padding=1)
    mid = F.avg_pool2d(x, 7, stride=1, padding=3)
    coarse = F.avg_pool2d(x, 13, stride=1, padding=6)
    return torch.cat(((x-fine)/3., (fine-mid)/5., (mid-coarse)/8.), 1)[..., 7:-7, 7:-7]


def log_power(x):
    return torch.log1p(F.avg_pool2d(bands(x).square(), 8, stride=6))


class PatchCritic(nn.Module):
    """Discriminate a short exposure conditional on the blurred observation."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, 3, stride=2), nn.LeakyReLU(.2),
            nn.Conv2d(16, 24, 3, stride=2), nn.LeakyReLU(.2),
            nn.Conv2d(24, 32, 3, stride=2), nn.LeakyReLU(.2),
            nn.Conv2d(32, 1, 1))

    def forward(self, observation, view):
        if observation.shape != view.shape:
            raise ValueError("Need one observation per predicted view")
        return self.net(torch.cat((bands(observation), bands(view)), 1))


def critic_loss(model, observation, generated, actual):
    pos = model(observation, actual)
    neg = model(observation, generated.detach())
    return .5*((pos-1.).square().mean()+neg.square().mean())


def texture_loss(model, observation, generated, actual):
    # Symmetric exposure pairs need not have a known chronological order.
    fake, real = log_power(generated), log_power(actual)
    grouped = lambda x: x.reshape(-1, 2, *x.shape[1:]).mean(1)
    regional = (grouped(fake)-grouped(real)).abs().mean()
    adversarial = (model(observation, generated)-1.).square().mean()
    return regional+.18*adversarial

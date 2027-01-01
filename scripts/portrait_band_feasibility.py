"""Optimize joint signed band agreement and RMS feasibility on training crops."""
import torch
from torch.nn import functional as F

from portrait_wide_shutter import loss as coverage


def defect(p, t, threshold):
    """Pairwise angular, gain-dependent concordance and shell shortfalls."""
    p, t = p.flatten(2), t.flatten(2)
    pp = p.square().mean(2).unsqueeze(2)
    tt = t.square().mean(2).unsqueeze(1)
    dot = p@t.transpose(1, 2)/p.shape[-1]
    # Regularize low-energy patches so quantization noise has little influence.
    cosine = dot/torch.sqrt((pp+.04)*(tt+.04))
    concordance = 2*dot/(pp+tt+.08)
    log_gain = .5*((pp+.04).log()-(tt+.04).log())
    return (tt/(tt+.16))*(F.relu(threshold-cosine)
                          + F.relu(threshold-concordance)
                          + .5*F.relu(log_gain.abs()-.40))


def loss(pred, truth):
    base = coverage(pred, truth)
    x = torch.cat((pred, truth), 1)
    prev = x
    penalties = []
    for radius, target in ((1., .30), (2.5, .45)):
        half = int(3*radius+.5)
        v = torch.arange(-half, half+1, device=x.device, dtype=x.dtype)
        k = torch.softmax(-.5*(v/radius)**2, 0)
        w = k.expand(9, 1, 1, -1).contiguous()
        low = F.conv2d(x, w, padding=(0, half), groups=9)
        low = F.conv2d(low, w.transpose(2, 3), padding=(half, 0), groups=9)
        band = (prev-low)[..., 10:-10, 10:-10]
        penalties.append(defect(band[:, :5], band[:, 5:], target))
        prev = low
    joint = torch.stack(penalties).amax(0)
    near = joint.amin(1)
    return base+.9*near.amax(1).mean()+.6*near.mean()+.35*joint[:, 0].mean()

"""Four-view training with appearance preference under uncertain alignment."""
import torch
from torch.nn import functional as F
from portrait_band_loss import _metric, _ORDERS


def _gradient_matches(predictions, references):
    # Hold output pixels fixed. Each reference displacement uses real pixels.
    stack = torch.cat((predictions, references), 1)
    smooth = F.avg_pool2d(stack, 5, 1)
    dx = smooth[..., 1:-1, 2:]-smooth[..., 1:-1, :-2]
    dy = smooth[..., 2:, 1:-1]-smooth[..., :-2, 1:-1]
    g = torch.stack((dx, dy), 2)
    def unit(v):
        return F.normalize(v.flatten(-3), dim=-1, eps=1.)
    p = unit(g[:, :4, :, 5:-5, 5:-5])
    r = torch.stack([g[:, 4:, :, 5+y:-5+y, 5+x:-5+x]
                     for x, y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))], 1)
    return p[:, None]@unit(r).transpose(-1, -2)


def robust_loss(output, target):
    if (output.ndim != 4 or output.shape[1] != 5 or output[:, 1:].shape != target.shape
            or min(output.shape[-2:]) < 24):
        raise ValueError("Expected a center and four equally sized views")
    stack = torch.cat((output, target), 1)
    distance = 0.
    prev = stack
    for width in (3, 7, 13):
        low = F.avg_pool2d(stack, width, 1, width//2)
        band = prev-low
        distance += _metric(band[:, :5], band[:, 5:])
        prev = low
    sim = _gradient_matches(output[:, 1:], target)
    # Compare with competing candidates at the same displacement.
    best = sim.topk(2, dim=2)
    axis = torch.arange(4, device=stack.device)
    competitor = torch.where(best.indices[:, :, :1] == axis[None, None, :, None],
                             best.values[:, :, 1:2], best.values[:, :, :1])
    margin = F.relu(.025+competitor-sim).amax(1)
    cost = distance[:, 1:]+.8*(1-sim.amin(1))+.45*margin
    orders = torch.tensor(_ORDERS, device=stack.device)
    joint = cost[:, axis, orders].mean(-1).amin(1)
    center = target.mean(1)
    def mae(v):
        return (v-center)[..., 7:-7, 7:-7].abs().mean()/16.
    return (joint.mean()+.4*distance[:, 0].mean()
            +mae(output[:, 1:].mean(1))+.5*mae(output[:, 0]))

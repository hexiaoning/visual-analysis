"""Set supervision of four sharp views using bandwise signed concordance."""
from itertools import permutations
import torch
from torch.nn import functional as F

_ORDERS = tuple(permutations(range(4)))


def _metric(a, b):
    a = a[..., 7:-7, 7:-7].flatten(2)
    b = b[..., 7:-7, 7:-7].flatten(2)
    aa = a.square().mean(-1).unsqueeze(2)
    bb = b.square().mean(-1).unsqueeze(1)
    xy = a@b.transpose(1, 2)/a.shape[-1]
    # The one-level floor prevents nearly flat regions dominating learning.
    discrepancy = (aa+bb-2*xy).clamp_min(0)/(aa+bb+1.)
    mismatch = ((aa+1.).log()-(bb+1.).log()).abs()
    return discrepancy+.16*mismatch


def assignment_loss(outputs, truth):
    """Optimize all frames together without privileging a temporal order."""
    if (outputs.ndim != 4 or outputs.shape[1] != 5 or min(outputs.shape[-2:]) < 24
            or outputs[:, 1:].shape != truth.shape):
        raise ValueError("Need a center, four predictions and four aligned references")
    stack = torch.cat((outputs, truth), 1)
    prev = stack
    distance = 0.
    for width in (3, 7, 13):
        low = F.avg_pool2d(stack, width, stride=1, padding=width//2)
        band = prev-low
        distance = distance+_metric(band[:, :5], band[:, 5:])
        prev = low
    order = torch.tensor(_ORDERS, device=stack.device)
    indices = torch.arange(4, device=stack.device)
    cost = distance[:, 1:][:, indices, order].mean(-1)
    joint = cost.amin(1)
    residual = outputs[:, 1:].mean(1)-truth.mean(1)
    mean_error = residual[..., 7:-7, 7:-7].abs().mean()/16.
    anchor = (outputs[:, 0]-truth.mean(1))[..., 7:-7, 7:-7].abs().mean()/16.
    return joint.mean()+.4*distance[:, 0].mean()+mean_error+.5*anchor

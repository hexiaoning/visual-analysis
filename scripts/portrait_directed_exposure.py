"""Resolve training time reversal by the horizontal brightness-constancy term."""
import torch
from torch.nn import functional as F

from portrait_temporal_basis import trajectory_loss


def rightward(truth):
    """Orient a whole exposure so endpoint change opposes the x gradient."""
    if truth.ndim != 4 or truth.shape[1] != 4 or min(truth.shape[2:]) < 16:
        raise ValueError("Expected four ordered exposure frames per patch")
    blurred = F.avg_pool2d(truth, 7, stride=1)
    dx = blurred[..., 4:]-blurred[..., :-4]
    dt = (blurred[:, 1:]-blurred[:, :-1])[..., 2:-2]
    evidence = (dt*(dx[:, 1:]+dx[:, :-1])).sum((1, 2, 3), keepdim=True)
    return torch.where(evidence > 0, truth.flip(1), truth)


def directed_loss(outputs, truth):
    return trajectory_loss(outputs, rightward(truth), directed=True)

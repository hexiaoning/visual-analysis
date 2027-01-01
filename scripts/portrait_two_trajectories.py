"""Alternative short-exposure sequences conditioned on one luminance image."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_band_loss import _metric
from portrait_phase_decoder import PhaseDecoder


class TwoTrajectories(PhaseDecoder):
    """Predict two independently centered sequences at four exposure phases."""

    def __init__(self):
        super().__init__()
        self.decode[-1] = nn.Conv2d(12, 8, 3, padding=1, bias=False)
        self.register_buffer("weights", torch.tensor([1., 2., 2., 1.]).view(1, 4, 1, 1)/6.)

    def forward(self, x):
        raw = super().forward(x).reshape(x.shape[0], 2, 4, *x.shape[2:])
        centered = raw-(raw*self.weights).sum(2, keepdim=True)
        return x+centered.flatten(1, 2)


def loss(pred, truth):
    """Assign one entire clip and direction per patch; supervise both alternatives."""
    if pred.ndim != 4 or pred.shape[1] != 8 or truth.shape != pred[:, :4].shape:
        raise ValueError("Expected eight predictions and four reference frames")
    stack = torch.cat((pred, truth), 1)
    cost = 0.
    for width in (3, 7, 13):
        low = F.avg_pool2d(stack, width, 1, width//2)
        band = (stack-low)[..., 6:-6, 6:-6]
        cost = cost+_metric(band[:, :8], band[:, 8:])
        stack = low
    cost = cost.reshape(-1, 2, 4, 4)
    p = pred.reshape(-1, 2, 4, *truth.shape[-2:])
    errors = []
    for c, t in [(cost, truth), (cost.flip(3), truth.flip(1))]:
        per_frame = c.diagonal(dim1=2, dim2=3)
        velocity = (p.diff(dim=2)-t.diff(dim=1)[:, None])[..., 10:-10, 10:-10]
        errors.append(.6*per_frame.mean(2)+.4*per_frame.amax(2)
                      +velocity.abs().mean((2, 3, 4))/20.)
    best_direction = torch.minimum(*errors)
    return (.84*best_direction.amin(1)+.16*best_direction.mean(1)).mean()

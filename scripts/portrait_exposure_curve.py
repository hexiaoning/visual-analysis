"""Single-exposure temporal decomposition in an integrated Legendre basis."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_band_loss import _metric
from portrait_phase_decoder import PhaseDecoder
from portrait_shutter_integral import average_coefficients


def evaluate_path(x, coefficients, intervals, *, free_bias=False):
    basis = [average_coefficients(a, b) for a, b in intervals]
    if free_bias:
        basis = [(1., *row[:3]) for row in basis]
    weights = x.new_tensor(basis)
    return x+F.conv2d(coefficients, weights[:, :, None, None])


class ExposureCurve(PhaseDecoder):
    """Predict per-pixel temporal coefficients, not separate image heads."""

    def __init__(self):
        super().__init__()
        self.decode[-1] = nn.Conv2d(12, 4, 3, padding=1, bias=False)

    def forward(self, x):
        return super().forward(x)-x


def loss(x, coefficients, target, *, free_bias=False):
    if target.ndim != 4 or target.shape != coefficients.shape or target.shape[1] != 4:
        raise ValueError("Expected four temporal coefficients and four views")
    intervals = [((j-1)/7., (j+1)/7.) for j in (-6, -2, 2, 6)]
    pred = evaluate_path(x, coefficients, intervals, free_bias=free_bias)
    stack = torch.cat((pred, target), 1)
    distance = 0.
    for width in (3, 7, 13):
        low = F.avg_pool2d(stack, width, 1, width//2)
        band = (stack-low)[..., 6:-6, 6:-6]
        distance = distance+_metric(band[:, :4], band[:, 4:])
        stack = low
    def cost(d, t):
        detail = d.diagonal(dim1=1, dim2=2)
        delta = (pred-t)[..., 10:-10, 10:-10]
        change = delta.diff(dim=1)
        return (.65*detail.mean(1)+.35*detail.amax(1)
                +delta.abs().mean((1, 2, 3))/32.+change.abs().mean((1, 2, 3))/60.)
    return torch.minimum(cost(distance, target), cost(distance.flip(2), target.flip(1))).mean()

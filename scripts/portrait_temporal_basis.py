"""Four ordered exposure samples up to a single time reversal per crop."""
import torch
from torch.nn import functional as F

from portrait_band_loss import _metric
from portrait_burst_luma import Burst


class TemporalBasis(Burst):
    """Predict an anchor, mean and three discrete temporal modes per pixel."""

    def forward(self, x):
        modes = super().forward(x) - x
        anchor, mean, linear, bend, cubic = modes.chunk(5, 1)
        outer = mean + .5*bend
        inner = mean - .5*bend
        a = .75*linear + .125*cubic
        b = .25*linear - .375*cubic
        return x + torch.cat((anchor, outer-a, inner-b, inner+b, outer+a), 1)


def trajectory_loss(outputs, truth, *, directed=False):
    """Fit every band and temporal difference with one shared direction."""
    if (outputs.ndim != 4 or outputs.shape[1] != 5 or min(outputs.shape[-2:]) < 24
            or outputs[:, 1:].shape != truth.shape):
        raise ValueError("Expected anchor and four views with four matching targets")
    stack = torch.cat((outputs, truth), 1)
    previous = stack
    distance = 0.
    for width in (3, 7, 13):
        low = F.avg_pool2d(stack, width, stride=1, padding=width//2)
        band = previous-low
        distance = distance+_metric(band[:, :5], band[:, 5:])
        previous = low
    views = outputs[:, 1:]
    step = views.diff(dim=1)
    costs = []
    for target, matrix in ((truth, distance), (truth.flip(1), distance.flip(2))):
        error = (step-target.diff(dim=1))[..., 7:-7, 7:-7]
        speed = error.abs().mean((1, 2, 3))/32.
        costs.append(matrix[:, 1:].diagonal(dim1=1, dim2=2).mean(1)+.35*speed)
        if directed:
            break
    center = truth.mean(1)
    residual = (views.mean(1)-center).abs()+.5*(outputs[:, 0]-center).abs()
    return ((costs[0] if directed else torch.minimum(*costs)).mean()+.4*distance[:, 0].mean()
            +residual[..., 7:-7, 7:-7].mean()/16.)

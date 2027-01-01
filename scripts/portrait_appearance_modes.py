"""Single-image texture hypotheses with local supervision of visible variation."""
import torch
from torch.nn import functional as F

from portrait_band_loss import assignment_loss
from portrait_phase_decoder import PhaseDecoder


class AppearanceModes(PhaseDecoder):
    """Predict a central estimate and four deviations with zero mean."""

    def forward(self, x):
        raw = super().forward(x)
        center, modes = raw[:, :1], raw[:, 1:]
        return torch.cat((center, center+(modes-modes.mean(1, keepdim=True))), dim=1)


def variation_error(pred, target):
    """Compare local covariance and magnitude without building pixel-pair matrices."""
    if (pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 4
            or min(pred.shape[-2:]) < 32):
        raise ValueError("Need two groups of four aligned views of size >=32")
    stack = torch.cat((pred, target), 0)
    stack = stack-stack.mean(1, keepdim=True)
    # The low pass retains changes in shadow and newly visible skin.
    low = F.avg_pool2d(stack, 7, 1, 3)
    errors = []
    for band in (stack-low, low):
        tiles = F.unfold(band[..., 4:-4, 4:-4], 16, stride=12)
        a, b = tiles.transpose(1, 2).reshape(len(stack), -1, 4, 256).chunk(2)

        def product(u, v):
            return ((u @ v.transpose(-2, -1))/1024.).square().sum((-1, -2))

        aa, bb, ab = product(a, a), product(b, b), product(a, b)
        shape = (aa+bb-2*ab).clamp_min(0)/(aa+bb+1.)
        power = (a.square().mean(2).add(1.).log()
                 - b.square().mean(2).add(1.).log()).abs().mean(-1)
        errors.append((shape+.45*power).mean())
    return torch.stack(errors).mean()


def loss(output, target):
    return assignment_loss(output, target)+.65*variation_error(output[:, 1:], target)

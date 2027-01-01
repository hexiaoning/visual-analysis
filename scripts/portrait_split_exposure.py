"""Separate smooth exposure bias from zero-mean temporal detail."""
from torch import cat, jit, nn
from torch.nn import functional as F

from portrait_exposure_curve import ExposureCurve, loss as curve_loss


def merge_bands(raw):
    """Return P0..P4, with a spatially smooth P0 and no coarse P4."""
    if not jit.is_tracing() and (raw.ndim != 4 or raw.shape[1] != 8):
        raise ValueError("Expected four coarse and four detail channels")
    low = F.avg_pool2d(raw, 7, 1, 3, count_include_pad=False)
    fine = raw[:, 4:]-low[:, 4:]
    return cat((low[:, :1], low[:, 1:4]+fine[:, :3], fine[:, 3:]), 1)


class SplitExposure(ExposureCurve):
    def __init__(self):
        super().__init__()
        self.decode[-1] = nn.Conv2d(12, 8, 3, padding=1, bias=False)

    def forward(self, x):
        return merge_bands(super().forward(x))


def loss(x, coefficients, target):
    if coefficients.ndim != 4 or coefficients.shape[1] != 5:
        raise ValueError("Expected P0 through P4")
    return curve_loss(x+coefficients[:, :1], coefficients[:, 1:], target)

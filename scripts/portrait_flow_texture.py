"""Joint geometry and texture hypotheses for a single exposure."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_wide_shutter import WideShutter, loss as coverage_loss


class FlowTexture(nn.Module):
    """Deform four texture estimates while leaving the shared view unwarped."""

    def __init__(self):
        super().__init__()
        self.texture = WideShutter()
        self.motion = nn.Sequential(
            nn.Conv2d(2, 16, 5, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 8, 1))

    def displacement(self, x):
        low = F.avg_pool2d(x, 4, 4)
        high = (low-F.avg_pool2d(low, 5, 1, 2, count_include_pad=False))/24.
        signals = torch.cat((high, high.abs()), 1)
        field = F.interpolate(self.motion(signals), size=x.shape[-2:],
                              mode='bilinear', align_corners=False)
        field = 2.5*field.tanh().reshape(x.shape[0], 4, 2, *x.shape[-2:])
        return field-field.mean(1, keepdim=True)

    def forward(self, x):
        estimates = self.texture(x)
        n, _, h, w = x.shape
        field = self.displacement(x)
        ys = torch.arange(h, device=x.device, dtype=x.dtype)
        xs = torch.arange(w, device=x.device, dtype=x.dtype)
        gx = 2.*(field[:, :, 0]+xs)/(w-1)-1.
        gy = 2.*(field[:, :, 1]+ys[:, None])/(h-1)-1.
        grid = torch.stack((gx, gy), -1).reshape(n*4, h, w, 2)
        warped = F.grid_sample(estimates[:, 1:].reshape(n*4, 1, h, w), grid,
                               padding_mode='border', align_corners=True)
        return torch.cat((estimates[:, :1], warped.reshape(n, 4, h, w)), 1)


def spread_error(pred, truth):
    """Match spatial maps of between-view variation in two frequency bands."""
    def scale(z):
        delta = z-z.mean(1, keepdim=True)
        energy = F.avg_pool2d(delta.square().mean(1, keepdim=True), 8, 8)
        return (energy+1.).log()
    stack = torch.cat((pred, truth), 1)
    loss = 0.
    for size in (5, 13):
        low = F.avg_pool2d(stack, size, 1, size//2, count_include_pad=False)
        band = (stack-low)[..., 8:-8, 8:-8]
        loss = loss + (scale(band[:, :4])-scale(band[:, 4:])).abs().mean()
        stack = low
    return loss


def loss(pred, truth):
    return coverage_loss(pred, truth)+.22*spread_error(pred[:, 1:], truth)

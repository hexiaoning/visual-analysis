"""Predict sharp texture and a smooth local exposure path from one crop."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_phase_decoder import PhaseDecoder
from portrait_band_loss import assignment_loss


class LocalTransport(PhaseDecoder):
    """Share a sharp anchor while estimating motion at one eighth resolution."""

    def __init__(self):
        super().__init__()
        self.decode[-1] = nn.Conv2d(12, 1, 3, padding=1, bias=False)
        self.motion = nn.Sequential(
            nn.AvgPool2d(4), nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.SiLU(), nn.Conv2d(24, 3, 3, padding=1, bias=False))

    def forward(self, x, with_motion=False):
        n, _, h, w = x.shape
        if not torch.jit.is_tracing() and (
                x.shape[1] != 1 or min(h, w) < 32 or h % 8 or w % 8):
            raise ValueError("Expected luminance with sides divisible by eight and >=32")
        smooth = F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        coarse = F.avg_pool2d(smooth, 11, 1, 5, count_include_pad=False)
        bands = torch.cat(((x-smooth)/8., (smooth-coarse)/16.), 1)
        z = self.entry(F.pixel_unshuffle(bands, 2))
        for step in self.blocks:
            z = z+step(z)
        delta = self.decode(F.pixel_shuffle(self.expand(z), 2))
        center = x+64.*torch.tanh(delta*.25)
        params = self.motion(z)
        velocity = 9.*torch.tanh(params[:, :2])*torch.sigmoid(params[:, 2:])
        flow = F.interpolate(velocity, scale_factor=8, mode='bilinear', align_corners=False)
        views = sample_path(center, flow)
        return (views, velocity) if with_motion else views


def sample_path(center, flow):
    """Use the same trajectory in all four views; zero velocity keeps a pixel still."""
    n, _, h, w = center.shape
    y = torch.arange(h, device=center.device, dtype=center.dtype).view(1, h, 1)
    x = torch.arange(w, device=center.device, dtype=center.dtype).view(1, 1, w)
    views = [center]
    for t in (-1., -1./3, 1./3, 1.):
        grid = torch.stack(((x+t*flow[:, 0])*(2./(w-1))-1.,
                            (y+t*flow[:, 1])*(2./(h-1))-1.), 3)
        views.append(F.grid_sample(center, grid, mode='bicubic',
                                   padding_mode='border', align_corners=True))
    return torch.cat(views, dim=1)


def velocity_loss(prediction, reference):
    """Account for global time reversal but preserve local relative directions."""
    if (prediction.ndim != 4 or prediction.shape[1] != 2 or
            reference.shape != prediction.shape):
        raise ValueError("Expected two matching batches of two-channel vector fields")
    def cost(diff):
        return (diff.square().sum(1)+.04).sqrt().mean((1, 2))
    return torch.minimum(cost(prediction-reference), cost(prediction+reference)).mean()-.2

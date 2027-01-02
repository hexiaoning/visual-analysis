"""Contextual detail prediction and continuous sensor correction for strip images."""
import torch
from torch import nn
import torch.nn.functional as F


def correction(x, low):
    """Redistribute the measured residual smoothly before imposing exact means."""
    for _ in range(2):
        error = low-F.avg_pool2d(x, (4, 16))
        x = x+F.interpolate(error, scale_factor=(4, 16), mode='bicubic', align_corners=False)
    error = low-F.avg_pool2d(x, (4, 16))
    return x+error.repeat_interleave(4, -2).repeat_interleave(16, -1)


class BandNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(10, 32, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv2d(32, 32, 3, padding=d, dilation=d),
                          nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1))
            for d in (1, 2, 1)])
        self.up = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.PixelShuffle(2),
                                nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1),
                                nn.SiLU(), nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2))

    def forward(self, low):
        if low.ndim != 4 or low.shape[1] != 1 or min(low.shape[-2:]) < 2:
            raise ValueError('expected single-channel NCHW measurements')
        q = F.interpolate(low, scale_factor=(1, 4), mode='bicubic', align_corners=False)
        w = q.size(-1)
        phase = torch.arange(w, device=q.device, dtype=q.dtype)*1.570796327
        padded = F.pad(q, (4, 4, 1, 1), mode='replicate')
        diff = [(padded[:, :, 1+y:1+y+q.size(-2), 4+x:4+x+w]-q)/16.
                for x, y in ((0, -1), (0, 1), (-2, 0), (2, 0), (-4, 0), (4, 0))]
        channels = [(q-128.)/64., (low.repeat_interleave(4, -1)-q)/16.,
                    phase.cos().expand_as(q), phase.sin().expand_as(q), *diff]
        x = self.stem(torch.cat(channels, 1))
        for block in self.blocks:
            x = x+.5*block(x)
        base = F.interpolate(low, scale_factor=(4, 16), mode='bicubic', align_corners=False)
        return correction(base+16.*self.up(x), low)


def objective(pred, target):
    def filter_band(x):
        # Separable binomial smoothing at one pixel, without zero edge padding.
        def axis(q):
            a = F.pad(q, (2, 2, 0, 0), mode='replicate')
            return (a[..., :-4]+4*a[..., 1:-3]+6*q+4*a[..., 3:-1]+a[..., 4:])/16.
        return axis(axis(x).transpose(-2, -1)).transpose(-2, -1)
    def local(a, b):
        pool = lambda q: F.avg_pool2d(q, 16)
        aa, bb = pool(a.square()), pool(b.square())
        distance = pool((a-b).square())/(aa+bb+.25)
        ratio = (torch.log(aa+.25)-torch.log(bb+.25)).abs()
        return (distance+.11*ratio).mean()
    x = torch.cat([pred, target], 1)
    fine = filter_band(x)
    mid = F.avg_pool2d(fine, 7, 1, 3, count_include_pad=False)
    return ((pred-target).abs().mean()/26.+local(*(x-fine).chunk(2, 1))
            +local(*(fine-mid).chunk(2, 1)))
"""Learn sub-strip detail at four horizontal phases per sensor cell."""
import torch
from torch import nn
import torch.nn.functional as F


class Substrip(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(8, 32, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(32, 16, 3, padding=1), nn.PixelShuffle(4))

    def forward(self, low):
        if low.ndim != 4 or low.shape[1] != 1 or min(low.shape[2:]) < 2:
            raise ValueError('expected a batch of single-channel observations')
        b, _, h, w = low.shape
        q = F.interpolate(low, scale_factor=(1, 4), mode='bicubic', align_corners=False)
        p = F.pad(q, (2, 2, 1, 1), mode='replicate')
        diffs = [(p[:, :, y:y+h, x:x+4*w]-q)/16. for x, y in
                 ((2, 0), (2, 2), (0, 1), (4, 1))]
        phase = torch.arange(4, device=q.device, dtype=q.dtype).repeat(w)*1.57079633
        repeated = low.repeat_interleave(4, -1)
        x = torch.cat([(q-128.)/64., (repeated-q)/16., *diffs,
                       phase.cos().expand_as(q), phase.sin().expand_as(q)], 1)
        center = F.interpolate(low, scale_factor=(4, 16), mode='bicubic', align_corners=False)
        z = center+16.*self.layers(x)
        delta = low-F.avg_pool2d(z, (4, 16))
        return z+delta.repeat_interleave(4, -2).repeat_interleave(16, -1)


def loss(pred, target):
    def smooth(a, k):
        return F.avg_pool2d(a, k, 1, k//2, count_include_pad=False)
    def cost(a, b):
        # Normalize by local energy, weighting fine detail in low-contrast regions.
        def cell(x):
            return F.avg_pool2d(x, 16)
        aa, bb = cell(a*a), cell(b*b)
        return ((cell((a-b)**2)/(aa+bb+.5)) +
                .065*(torch.log(aa+.5)-torch.log(bb+.5)).abs()).mean()
    pair = torch.cat([pred, target], 1)
    band = smooth(pair, 3)
    return ((pred-target).abs().mean()/20. + cost(*(pair-band).chunk(2, 1))
            + cost(*(band-smooth(pair, 7)).chunk(2, 1)))
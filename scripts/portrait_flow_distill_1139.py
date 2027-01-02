"""Distill a set of local flow hypotheses from training-only reference registration."""
import torch
from torch import nn
from torch.nn import functional as F

from portrait_structure_fit_1138 import avg, resize, sample


def standard(x):
    r = x-avg(x, 9)
    return r/(avg(r.square(), 9)+.0016).sqrt()


class ModeFit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(32, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 10, 3, padding=1))

    def forward(self, low, guide):
        if (low.ndim != 4 or low.shape[1] != 1 or guide.ndim != 4 or low.size(2) < 4
                or guide.size(2) not in (low.size(2)*2, low.size(2)*4)):
            raise ValueError('expected 2x or 4x luminance pair')
        factor = guide.size(2)//low.size(2)
        if guide.shape != (*low.shape[:2], low.size(2)*factor, low.size(3)*factor):
            raise ValueError('grid mismatch')
        size = guide.shape[-2:]
        seen = resize(low, size)
        pred = resize(F.avg_pool2d(guide, factor), size)
        a, b, c = map(standard, (seen, pred, guide))
        r = seen-pred
        d = (r-avg(r, 9))*16.
        gx = F.pad(c[..., 2:]-c[..., :-2], (1, 1, 0, 0))
        gy = F.pad(c[..., 2:, :]-c[..., :-2, :], (0, 0, 1, 1))
        inputs = torch.cat((a, b, c, a-b, d, gx, gy, gx*d, gy*d,
                            torch.full_like(a, factor/4.)), dim=1)
        flow = avg(self.net(inputs), 3).reshape(len(guide), 5, 2, *size)
        center = 2.*torch.tanh(flow[:, :1])
        return torch.cat([center, center+1.8*torch.tanh(flow[:, 1:])], 1)


def loss(model, low, guide, sharp, teacher):
    """Train a central estimate and four alternatives, assigning entire patches."""
    modes = model(low, guide)
    b, k, _, h, w = modes.shape
    if sharp.shape != guide.shape or teacher.shape != (b, 2, h, w):
        raise ValueError('teacher shape mismatch')
    aligned = sample(guide.repeat_interleave(k, 0), modes.flatten(0, 1))
    residual = (standard(aligned)-standard(sharp.repeat_interleave(k, 0))).reshape(b, k, h, w)
    photo = residual.abs()
    distance = (modes-teacher[:, None]).abs().mean(2)
    per_pixel = photo+.5*distance
    cost = per_pixel[..., 4:-4, 4:-4].mean((-1, -2))
    # Soft assignment keeps training signals for ambiguous patches.
    weights = torch.softmax(-80.*cost[:, 1:].detach(), 1)
    mixture = (weights*cost[:, 1:]).sum(1).mean()
    smoothness = sum(modes.diff(dim=i).square().mean() for i in (-1, -2))
    return cost[:, 0].mean()+mixture+.25*smoothness


def reflect(low, guide, sharp, flow):
    return (low.flip(-1), guide.flip(-1), sharp.flip(-1),
            flow.flip(-1)*flow.new_tensor([-1., 1.]).view(1, 2, 1, 1))


@torch.no_grad()
def estimates(model, low, guide):
    if len(low) != 1 or not torch.isfinite(low).all() or not torch.isfinite(guide).all():
        raise ValueError('expected one finite pair')
    modes = model(low, guide)[0]
    reverse = model(low.flip(-1), guide.flip(-1))[0, 0].flip(-1)
    reverse[0].neg_()
    center = .5*(modes[0]+reverse)
    return torch.cat((center[None], modes), 0)


def local_consensus(low, guide, modes):
    """Blend local alternatives by native-grid consistency before output projection."""
    if (low.shape not in ((1, 1, 32, 32), (1, 1, 64, 64))
            or guide.shape != (1, 1, 128, 128) or modes.shape != (6, 2, 128, 128)
            or not torch.isfinite(modes).all()):
        raise ValueError('invalid local hypotheses')
    factor = 128//low.size(-1)
    proposals = torch.cat([torch.zeros_like(modes[:1]), modes])
    high = sample(guide.expand(len(proposals), -1, -1, -1), proposals)
    residual = F.avg_pool2d(high, factor)-low
    error = avg((residual-avg(residual, 5)).abs(), 3)
    # A robust floor avoids selecting a branch from rounding noise.
    temperature = .003+error.mean(0, keepdim=True)*.12
    weights = (-error/temperature).softmax(0)
    weights = F.interpolate(weights, size=guide.shape[2:], mode='bilinear', align_corners=False)
    return (weights*proposals).sum(0, keepdim=True)
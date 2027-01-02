"""Learn a display-independent low-resolution face estimate for a frozen prior."""
import torch
from torch import nn
import torch.nn.functional as F


class ScreenDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(6, 32, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv2d(32, 32, 3, dilation=d, padding=d),
                          nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1))
            for d in (1, 2, 3, 1)])
        self.head = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != 3 or min(x.shape[-2:]) < 8:
            raise ValueError('expected BGR crops')
        low = F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
        f = self.stem(torch.cat((2.*x-1., (x-low)*8.), 1))
        for block in self.blocks:
            f = f+.4*block(f)
        return x+.18*self.head(f)


def degrade(target, size, kind):
    """Training only. Synthesize spatially correlated screen artifacts after sampling."""
    n, c, h, w = target.shape
    if h != w or c != 3 or not 4 <= size <= h or kind not in (0, 1, 2):
        raise ValueError('invalid training crop')
    def random():
        return torch.rand(n, 1, 1, 1, device=target.device)
    a = F.interpolate(target, size=(size, size), mode='area')
    a = F.interpolate(a, size=(h, w), mode='bicubic', align_corners=False)
    a = a.clamp(0., 1.)
    strength = .15+.7*random()
    a = a+strength*(F.avg_pool2d(a, 3, 1, 1, count_include_pad=False)-a)
    grid = torch.arange(h, device=a.device, dtype=a.dtype)
    x, y = grid[None, :], grid[:, None]
    if kind == 1:
        tint = target.new_tensor([.56, .66, 1.]).view(1, 3, 1, 1)
        a = a.pow(1.6+1.1*random())*(tint+.16*random())
    if kind == 2:
        u = (x-w*(.2+.6*random()))/(1.4+3.*random())
        v = (y-h*(.2+.6*random()))/(.9+1.6*random())
        a = a+(.12+.32*random())*torch.exp(-.5*(u*u+v*v))
    for _ in range(2):
        phase = x*random()*2.9+y*random()*2.9+6.28*random()
        a = a+.065*random()*(a+.04)*torch.sin(phase)
    return (a+torch.randn_like(a)*.006).clamp(0., 1.)


def loss(pred, target):
    def penalty(d):
        return torch.sqrt(d*d+1.e-5).mean()
    residual = (pred-target)[:, :, 4:-4, 4:-4]
    return (penalty(residual)+.85*penalty(residual.diff(dim=-1))
            +.85*penalty(residual.diff(dim=-2)))


@torch.no_grad()
def prepare(model, clean):
    """Input is a 128-square, area-sampled, carrier-suppressed BGR tensor."""
    if clean.shape != (128, 128, 3) or clean.dtype != torch.uint8:
        raise ValueError('expected a 128-square BGR8 crop')
    x = clean.permute(2, 0, 1)[None].float()/255.
    results = [model(x.flip(d)).flip(d) for d in ((), (3,), (2,), (2, 3))]
    pred = torch.stack(results).mean(0)
    image = F.interpolate(pred, size=(512, 512), mode='bicubic', align_corners=False)
    return (image.clamp(0., 1.)*255.).round().byte()[0].permute(1, 2, 0)
"""Learn local displacement and uncertainty from observed block means."""
import torch
from torch import nn
from torch.nn import functional as F


def avg(a, n):
    return F.avg_pool2d(a, n, 1, n//2, count_include_pad=False)


def sample(a, flow):
    b, _, h, w = a.shape
    if flow.shape != (b, 2, h, w):
        raise ValueError('expected per-pixel (x,y) offsets')
    y, x = torch.meshgrid(torch.arange(h, device=a.device),
                          torch.arange(w, device=a.device), indexing='ij')
    grid = torch.stack(((x+.5+flow[:, 0])*2/w-1, (y+.5+flow[:, 1])*2/h-1), -1)
    return F.grid_sample(a, grid, padding_mode='border', align_corners=False)


def resize(a, size):
    return F.interpolate(a, size=size, mode='bicubic', align_corners=False)


class StructureFit(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(7, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 3, 3, padding=1))

    def forward(self, low, prior, factor):
        if (factor not in (2, 4) or low.ndim != 4 or low.shape[1] != 1
                or prior.shape != (*low.shape[:2], low.size(2)*factor, low.size(3)*factor)):
            raise ValueError('inconsistent observation')
        size = prior.shape[-2:]
        seen = resize(low, size)
        pred = resize(F.avg_pool2d(prior, factor), size)
        def norm(x):
            r = x-avg(x, 9)
            return r/(avg(r.square(), 9)+.0025).sqrt()
        a, b = norm(seen), norm(pred)
        feats = torch.cat((a, b, norm(prior), a-b, (seen-pred)*4.,
                           a*b, torch.full_like(a, factor/4.)), 1)
        out = self.layers(feats)
        flow = avg(out[:, :2].tanh()*2.5, 3)
        uncertainty = .08+1.5*out[:, 2:].sigmoid()
        return flow, uncertainty


def simulate(target, factor):
    """Generate a perturbed high-resolution guide, not an inference reference."""
    b = len(target)
    def noise(c, n):
        return torch.randn(b, c, n, n, device=target.device)
    size = target.shape[-2:]
    motion = resize(noise(2, 4), size)*torch.rand(b, 1, 1, 1, device=target.device)*1.3
    guide = sample(target, motion)
    guide = guide+.04*resize(noise(1, 3), size)+.012*noise(1, size[-1])
    guide += (guide-avg(guide, 3))*.3
    low = F.avg_pool2d(target, factor)
    return (low*255.).round()/255., guide, motion


def objective(net, target, factor):
    low, guide, motion = simulate(target, factor)
    flow, scale = net(low, guide, factor)
    error = flow+sample(motion, flow)
    aligned = sample(guide, flow)
    def core(x):
        return x[..., 3:-3, 3:-3]
    delta = aligned-target
    photometric = core(delta-avg(delta, 7)).abs().mean()
    likelihood = core(error.abs()/scale+scale.log()).mean()
    regularity = sum(flow.diff(dim=k).abs().mean() for k in (2, 3))
    return photometric*15.+likelihood+.2*regularity


def fit_flows(net, low, prior, iterations=36):
    """Infer offsets from one observation. Do not use references or a gallery."""
    if (low.shape not in ((1, 1, 32, 32), (1, 1, 64, 64))
            or prior.shape != (1, 1, 128, 128)
            or not torch.isfinite(low).all() or not torch.isfinite(prior).all()
            or iterations < 1):
        raise ValueError('expected a finite observation and guide')
    factor = 128//low.shape[-1]
    with torch.no_grad():
        center, uncertainty = net(low, prior, factor)
        center = avg(center, 5)
        uncertainty = avg(uncertainty, 7).clamp(.1, .9)
        axis = torch.linspace(-1., 1., 128, device=prior.device)
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        face = torch.exp(-.5*((x/.53)**6+((y-.12)/.5)**6))
        # Antithetic proposals share low-frequency displacements across
        # neighboring pixels so iris and eyelid edges travel together.
        rng = torch.Generator(device=prior.device).manual_seed(1138)
        random = torch.randn((2, 2, 9, 9), generator=rng, device=prior.device)
        diff = resize(random, (128, 128))*uncertainty*face*1.6
        initial = torch.cat([center, center+diff, center-diff])
    controls = torch.zeros((len(initial), 2, 24, 24), device=prior.device, requires_grad=True)
    opt = torch.optim.Adam([controls], lr=.11)
    for _ in range(iterations):
        motion = initial+resize(controls, (128, 128))*uncertainty
        predicted = F.avg_pool2d(sample(prior.expand(len(initial), -1, -1, -1), motion), factor)
        err = predicted-low
        # Ignore broad tone drift while anchoring gradients to measured samples.
        signal = (err-avg(err, 5)).square().add(.00004).sqrt().mean()
        gradient = sum(motion.diff(dim=i).square().mean() for i in (2, 3))
        cost = signal+.002*controls.square().mean()+.035*gradient
        opt.zero_grad()
        cost.backward()
        opt.step()
    result = initial+resize(controls.detach(), (128, 128))*uncertainty
    return torch.cat([center, result]), uncertainty
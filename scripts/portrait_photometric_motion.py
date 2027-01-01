"""Estimate motion independently of slow differences in illumination."""
import numpy as np
import torch
from torch.nn import functional as F

from portrait_inverse_render import render, smoothness


def affine_light(prediction, target, side):
    """Fit one regularized slope and intercept per cell, then interpolate."""
    if (prediction.ndim != 4 or target.shape != prediction.shape
            or not 1 <= side <= min(prediction.shape[-2:])):
        raise ValueError("Expected aligned images and a valid grid size")
    def pool(z):
        return F.adaptive_avg_pool2d(z, side)
    x, y = pool(prediction), pool(target)
    var = (pool(prediction.square())-x.square()).clamp_min(0.)
    cov = pool(prediction*target)-x*y
    gain = ((cov+.0016)/(var+.0016)).clamp(.65, 1.4)
    bias = (y-gain*x).clamp(-.30, .30)
    def expand(z):
        return F.interpolate(z, prediction.shape[-2:], mode='bilinear', align_corners=False)
    return expand(gain), expand(bias)


def fit(images, iterations=(24, 18)):
    if (images.shape != (3, 512, 512, 3) or images.dtype != np.uint8
            or len(iterations) != 2 or min(iterations) < 1):
        raise ValueError("Expected two BGR priors, one observation and two stages")
    x = torch.from_numpy(images.copy()).float().permute(0, 3, 1, 2)/255.
    y = (x*x.new_tensor([.114, .587, .299])[None, :, None, None]).sum(1, keepdim=True)
    offset = torch.zeros(2, 2, 12, 12)
    velocity = torch.eye(2)[:, :, None, None].expand(-1, -1, 5, 5).clone()*5.
    bend = torch.zeros_like(velocity)
    losses = []
    for size, cells, steps, rate in zip((112, 192), (14, 36), iterations, (.85, .48)):
        offset = F.interpolate(offset.detach(), (cells, cells), mode='bicubic', align_corners=True)
        params = [p.detach().requires_grad_() for p in (offset, velocity, bend)]
        opt = torch.optim.Adam(params, lr=rate)
        a = F.interpolate(y, (size, size), mode='area')
        target = a[2:].expand_as(a[:2])
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            offset, velocity, bend = params
            _, replay = render(a[:2], offset, velocity, bend, 5)
            with torch.no_grad():
                gain, bias = affine_light(replay, target, 12)
            error = (gain*replay+bias-target)[:, :, size//4:7*size//8, size//6:-size//6]
            def robust(z):
                return (z.square()+.00005).sqrt().mean()
            photo = robust(error)+.55*(robust(error.diff(dim=2))+robust(error.diff(dim=3)))
            prior = .000018*offset.square().mean()+.000009*velocity.square().mean()
            prior += .00009*bend.square().mean()+.0001*smoothness(offset)
            prior += .00007*smoothness(velocity)+.00015*smoothness(bend)
            (photo+prior).backward()
            opt.step()
        losses.append(float(photo.detach()))
    with torch.no_grad():
        center, replay = render(x[:2], offset, velocity, bend)
        gain, bias = affine_light(replay, x[2:].expand_as(replay), 12)
        def encode(tensor):
            return (tensor.permute(0, 2, 3, 1)*255).round().clamp(0, 255).byte().numpy()
        return encode(center), encode(replay), encode(gain*center+bias), encode(gain*replay+bias), losses

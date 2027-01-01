"""Fit two possible sharp appearances through a single time-integrated image."""
import numpy as np
import torch
from torch.nn import functional as F

from portrait_inverse_render import smoothness
from portrait_photometric_motion import affine_light


def expose(pair, offset, velocity, curve, steps=7):
    """Two priors sampled along the same trajectory, with linear temporal weights."""
    if (pair.ndim != 4 or pair.shape[0] != 2 or pair.shape[-1] != pair.shape[-2]
            or offset.shape[:2] != (2, 2) or velocity.shape[:2] != (1, 2)
            or velocity.shape != curve.shape or steps < 3 or steps % 2 == 0):
        raise ValueError("Expected two square crops, two offsets and a shared path")
    h = pair.shape[-1]
    axis = torch.linspace(-1., 1., h, dtype=pair.dtype, device=pair.device)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing='ij')[::-1], -1)
    def expand(z):
        return F.interpolate(z, (h, h), mode='bicubic', align_corners=True).permute(
            0, 2, 3, 1)[:, None]*(2./511.)
    time = torch.linspace(-1., 1., steps, dtype=pair.dtype, device=pair.device)
    t = time[None, :, None, None, None]
    v, b = expand(velocity), expand(curve)
    base = grid+expand(offset)
    coords = base+t*v+t.square()*b
    def sample(q):
        return F.grid_sample(pair, q.reshape(2, -1, h, 2), mode='bilinear',
                             align_corners=True, padding_mode='border')
    samples = sample(coords).reshape(2, pair.shape[1], steps, h, h)
    weights = torch.stack([1-time, 1+time])[:, None, :, None, None]
    contributions = (weights*samples).mean(2)
    # Only remove common camera translation in the delivered views.
    def local(z):
        return z-z[:, :, h//3:4*h//5, h//4:3*h//4].mean((2, 3), keepdim=True)
    ends = base+t[:, [0, -1]].transpose(0, 1)*local(v)+local(b)
    return sample(ends), contributions, contributions.mean(0, keepdim=True)


def fit(images, iterations=(24, 18)):
    if (images.shape != (3, 512, 512, 3) or images.dtype != np.uint8
            or len(iterations) != 2 or min(iterations) < 1):
        raise ValueError("Expected two BGR priors, one observation and two stages")
    x = torch.from_numpy(images.copy()).float().permute(0, 3, 1, 2)/255.
    y = (x*x.new_tensor([.114, .587, .299])[None, :, None, None]).sum(1, keepdim=True)
    offset = torch.zeros(2, 2, 12, 12)
    velocity = torch.zeros(1, 2, 7, 7)
    velocity[:, 0] = 4.
    velocity[:, 1] = 2.
    bend = torch.zeros_like(velocity)
    losses = []
    for size, cells, steps, rate in zip((112, 192), (14, 36), iterations, (.85, .48)):
        offset = F.interpolate(offset.detach(), (cells, cells), mode='bicubic', align_corners=True)
        params = [p.detach().requires_grad_() for p in (offset, velocity, bend)]
        opt = torch.optim.Adam(params, lr=rate)
        a = F.interpolate(y, (size, size), mode='area')
        target = a[2:]
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            offset, velocity, bend = params
            ends, parts, replay = expose(a[:2], offset, velocity, bend, 5)
            with torch.no_grad():
                gain, bias = affine_light(replay, target, 12)
            error = (gain*replay+bias-target)[:, :, size//4:7*size//8, size//6:-size//6]
            def robust(z):
                return (z.square()+.00005).sqrt().mean()
            photo = robust(error)+.55*(robust(error.diff(dim=2))+robust(error.diff(dim=3)))
            # Prevent a good average hiding two implausible partial exposures.
            photo = photo+.16*robust((gain*parts+bias-target)[:, :, size//4:7*size//8, size//6:-size//6])
            prior = .000018*offset.square().mean()+.000009*velocity.square().mean()
            prior += .00009*bend.square().mean()+.0001*smoothness(offset)
            prior += .00007*smoothness(velocity)+.00015*smoothness(bend)
            (photo+prior).backward()
            opt.step()
        losses.append(float(photo.detach()))
    with torch.no_grad():
        center, parts, replay = expose(x[:2], offset, velocity, bend)
        gain, bias = affine_light(replay, x[2:].expand_as(replay), 12)
        def encode(tensor):
            return (tensor.permute(0, 2, 3, 1)*255).round().clamp(0, 255).byte().numpy()
        return encode(center), encode(parts), encode(gain*center+bias), encode(gain*parts+bias), losses

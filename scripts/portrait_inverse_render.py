"""Fit smooth spatial deformation and nonuniform exposure to one observed crop."""
import numpy as np
import torch
from torch.nn import functional as F


def render(prior, displacement, velocity, curve, steps=7):
    """Return the unblurred center and the integrated exposure in image coordinates."""
    n, channels, h, w = prior.shape
    if steps < 3 or steps % 2 == 0 or h != w or displacement.shape[:2] != (n, 2):
        raise ValueError("Expected square images, 2D offsets and odd temporal sampling")
    y = torch.linspace(-1., 1., h, device=prior.device, dtype=prior.dtype)
    grid = torch.stack(torch.meshgrid(y, y, indexing='ij')[::-1], -1)
    def expand(z):
        z = F.interpolate(z, (h, w), mode='bicubic', align_corners=True)
        return z.permute(0, 2, 3, 1)[:, None]* (2./511.)
    t = torch.linspace(-1., 1., steps, device=y.device, dtype=y.dtype)[None, :, None, None, None]
    sample = grid+expand(displacement)+t*expand(velocity)+t.square()*expand(curve)
    # Pack temporal samples along the output height to share the source image.
    bank = F.grid_sample(prior, sample.reshape(n, steps*h, w, 2),
                         padding_mode='border', align_corners=True)
    bank = bank.reshape(n, channels, steps, h, w)
    return bank[:, :, steps//2], bank.mean(2)


def smoothness(z):
    return z.diff(dim=2).square().mean()+z.diff(dim=3).square().mean()


def fit(images, iterations=(30, 20)):
    """Two independent starts. The final image is the only observed target."""
    if images.shape != (3, 512, 512, 3) or images.dtype != np.uint8:
        raise ValueError("Expected two BGR priors and a single BGR8 observation")
    x = torch.from_numpy(images.copy()).float().permute(0, 3, 1, 2)/255.
    y = (x*x.new_tensor([.114, .587, .299])[None, :, None, None]).sum(1, keepdim=True)
    offset = torch.zeros(2, 2, 12, 12)
    v = torch.eye(2)[:, :, None, None].expand(-1, -1, 5, 5).clone()*4.
    bend = torch.zeros_like(v)
    losses = []
    for size, cells, steps, rate in zip((112, 192), (12, 30), iterations, (.85, .42)):
        offset = F.interpolate(offset.detach(), (cells, cells), mode='bicubic', align_corners=True)
        params = [p.detach().requires_grad_() for p in (offset, v, bend)]
        opt = torch.optim.Adam(params, lr=rate)
        a = F.interpolate(y, (size, size), mode='area')
        def band(z):
            return z-F.avg_pool2d(z, 11, 1, 5, count_include_pad=False)
        target = band(a[2:])
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            offset, v, bend = params
            _, replay = render(a[:2], offset, v, bend, 5)
            residual = (band(replay)-target)[:, :, size//4:7*size//8, size//6:-size//6]
            photo = (residual.square()+.0001).sqrt().mean()
            prior = .000025*offset.square().mean()+.000012*v.square().mean()
            prior = prior+.00012*bend.square().mean()+.00015*smoothness(offset)
            prior = prior+.00009*smoothness(v)+.0002*smoothness(bend)
            (photo+prior).backward()
            opt.step()
        losses.append(float(photo.detach()))
    with torch.no_grad():
        center, replay = render(x[:2], offset, v, bend)
        def encode(tensor):
            return (tensor.permute(0, 2, 3, 1)*255).round().clamp(0, 255).byte().numpy()
        return encode(center), encode(replay), losses

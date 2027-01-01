"""Train a directional exposure decoder using real and resampled short exposures."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples
from portrait_fit_texture_1018 import network, endpoints, loss


def integrate(frames, motion):
    """Resample four real frames at their respective positions on a linear track."""
    n, t, h, w = frames.shape
    if t != 4 or motion.shape != (n, 2) or min(h, w) < 2:
        raise ValueError('Expected four frames and a 2D half-track for each example')
    y, x = torch.meshgrid(torch.linspace(-1., 1., h, device=frames.device),
                          torch.linspace(-1., 1., w, device=frames.device), indexing='ij')
    coords = torch.stack([x, y], -1)
    track = motion*motion.new_tensor([2./(w-1), 2./(h-1)])
    times = torch.linspace(-1., 1., 4, device=frames.device)
    shifts = (track[:, None, :]*times[None, :, None]).reshape(-1, 1, 1, 2)
    shifted = F.grid_sample(frames.reshape(-1, 1, h, w), coords-shifts,
                            padding_mode='reflection', align_corners=True)
    return shifted.reshape(n, 4, h, w).mean(1, keepdim=True)


def batch(data, fields, rng, synthetic):
    tiles, moves = [], []
    for j in rng.integers(len(data), size=2):
        for cx, cy in ((192, 236), (320, 236), (256, 312), (256, 372)):
            x, y = (cx-32, cy-32)+rng.integers(-20, 21, 2)
            tiles.append(data[j, :, y:y+64, x:x+64])
            moves.append(fields[j, :, y:y+64, x:x+64])
    z = torch.tensor(np.stack(tiles), dtype=torch.float32)
    flow = torch.stack(moves)
    if rng.random() < .5:
        z, flow = z.flip(-1), flow.flip(-1)
        flow[:, 0] *= -1
    if not synthetic:
        return z[:, :1], flow, z[:, [1, 4]]
    # The common translation changes the exposure but cancels in the registered targets.
    track = torch.randn(2, 2).repeat_interleave(4, 0)*3.
    track = track.clamp(-9., 9.)
    frames = z[:, 1:]
    # Stretch the inter-frame motion of the facial parts separately from camera motion.
    extra = (flow.mean((2, 3))*float(rng.uniform(0., 1.8))).clamp(-6., 6.)
    raw = integrate(frames, track+extra)
    raw = raw+torch.randn_like(raw)*float(rng.uniform(.1, 1.3))
    # Sample the two extremes at their new positions. Do not include camera translation.
    truth = frames[:, [0, 3]]
    grid = torch.linspace(-1., 1., 64)
    y, x = torch.meshgrid(grid, grid, indexing='ij')
    shift = extra[:, None, None, :]*(2./63.)
    base = torch.stack((x, y), -1)
    ends = torch.stack((base+shift, base-shift), 1)
    moved = F.grid_sample(truth.reshape(-1, 1, 64, 64), ends.reshape(-1, 64, 64, 2),
                          padding_mode='reflection', align_corners=True)
    return raw, flow+extra[:, :, None, None], moved.reshape(-1, 2, 64, 64)


def train(data, fields, steps=1500):
    torch.manual_seed(1019)
    rng = np.random.default_rng(1019)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    fields = F.interpolate(torch.tensor(fields).permute(0, 3, 1, 2), (512, 512),
                           mode='bilinear', align_corners=False)
    for step in range(steps):
        x, flow, truth = batch(data, fields, rng, step % 3 != 0)
        predicted = endpoints(net, x, flow)
        error = loss(predicted, truth)
        opt.zero_grad()
        error.backward()
        opt.step()
        if step == steps*3//4:
            opt.param_groups[0]['lr'] = .0004
        if step % 100 == 0 or step == steps-1:
            print(step, error.item(), flush=True)
    return net.eval()


if __name__ == '__main__':
    torch.set_num_threads(2)
    model = train(load_samples(Path.cwd()), np.load('fields.npy'))
    np.savez('texture.npz', **{k: v.detach().numpy() for k, v in model.state_dict().items()})
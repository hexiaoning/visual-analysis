"""Multi-region supervision with a shared temporal direction per face."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples, network


def crops(data, rng, count):
    """Sample two eyes, nose and mouth from the same exposure, in order."""
    tiles = []
    for n in rng.integers(0, len(data), count):
        for cx, cy, rx in ((193, 240, 30), (319, 240, 30), (256, 312, 24), (256, 371, 45)):
            x = cx-24+rng.integers(-rx, rx+1)
            y = cy-24+rng.integers(-16, 17)
            tiles.append(data[n, :, y:y+48, x:x+48])
    return np.stack(tiles)


def concordance(a, b):
    denom = a.square().mean(2, keepdim=True)+b.square().mean(2)[:, None]+.05
    return (2./a.shape[2])*(a@b.transpose(1, 2))/denom


def shared_loss(score, motion):
    """Pick one order and a single winning head per reference across all regions."""
    if score.shape[0] % 4 or score.shape[1:] != (5, 4) or motion.shape != score[:, 1:].shape:
        raise ValueError("Incomplete face or incorrect branch count")
    absolute = score.reshape(-1, 4, 5, 4).mean(1)
    relative = motion.reshape(-1, 4, 4, 4).mean(1)
    joint = .7*absolute[:, 1:]+.3*relative
    forward = joint.diagonal(dim1=1, dim2=2).mean(1)
    reverse = joint.flip(2).diagonal(dim1=1, dim2=2).mean(1)
    return (1.-.25*absolute[:, 0].mean()-.4*absolute[:, 1:].max(1).values.mean()
            -.35*torch.maximum(forward, reverse).mean())


def loss(output, truth):
    z = torch.cat([output, truth], 1)
    absolute, relative = 0., 0.
    for kernel, weight in [(3, .35), (5, .4), (9, .25)]:
        low = F.avg_pool2d(z, kernel, 1, kernel//2)
        band = (z-low)[:, :, 10:-10, 10:-10].flatten(2)
        z = low
        a, b = band[:, :5], band[:, 5:]
        absolute = absolute+weight*concordance(a, b)
        changes = a[:, 1:]-a[:, 1:].mean(1, keepdim=True)
        relative = relative+weight*concordance(changes, b-b.mean(1, keepdim=True))
    return shared_loss(absolute, relative)


def train(data, steps=1000):
    torch.manual_seed(972)
    rng = np.random.default_rng(972)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        batch = crops(data, rng, 3)
        batch = torch.tensor(batch, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        features = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        y = x+32.*torch.tanh(net(features))
        error = loss(y, batch[:, 1:])+.00005*(y-x).square().mean()
        opt.zero_grad()
        error.backward()
        opt.step()
        if i%100 == 0 or i == steps-1:
            print(i, float(error.detach()), flush=True)
        if i == steps*3//4:
            opt.param_groups[0]['lr'] = .0005
    return net


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path.cwd()
    model = train(load_samples(folder)).eval()
    probe = torch.randn(1, 1, 48, 48)
    with torch.no_grad():
        predicted = model(probe).numpy()
    np.savez('model.npz', probe=probe.numpy(), predicted=predicted,
             **{k: v.detach().numpy() for k, v in model.state_dict().items()})
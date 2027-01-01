"""Train on packed 2x2 neighborhoods with shared multi-region supervision."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples
from portrait_fit_coherent_974 import loss


def network():
    layers = []
    for i, dilation in enumerate([1, 2, 3, 2, 1]):
        layers.append(torch.nn.Conv2d(4 if i == 0 else 24, 20 if i == 4 else 24,
                                      3, padding=dilation, dilation=dilation))
        if i < 4:
            layers.append(torch.nn.LeakyReLU(.15))
    return torch.nn.Sequential(*layers)


def predict(net, x):
    return F.pixel_shuffle(net(F.pixel_unshuffle(x, 2)), 2)


def crops(data, rng, count):
    """Sample two eyes, nose and mouth from the same exposure, in order."""
    tiles = []
    for n in rng.integers(0, len(data), count):
        for cx, cy, rx in ((193, 240, 30), (319, 240, 30), (256, 312, 24), (256, 371, 45)):
            x = cx-32+rng.integers(-rx, rx+1)
            y = cy-32+rng.integers(-16, 17)
            tiles.append(data[n, :, y:y+64, x:x+64])
    return np.stack(tiles)


def train(data, steps=1000):
    torch.manual_seed(972)
    rng = np.random.default_rng(972)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        batch = crops(data, rng, 2)
        batch = torch.tensor(batch, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        features = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        y = x+32.*torch.tanh(predict(net, features))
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
        predicted = predict(model, probe).numpy()
    np.savez('model.npz', probe=probe.numpy(), predicted=predicted,
             **{k: v.detach().numpy() for k, v in model.state_dict().items()})
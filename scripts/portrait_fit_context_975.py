"""Condition two layers of the local model on one descriptor per face."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples, network
from portrait_fit_coherent_974 import loss
from portrait_context_975 import context


class Conditioned(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.local = network()
        self.gates = torch.nn.Sequential(torch.nn.Linear(176, 32), torch.nn.Tanh(),
                                         torch.nn.Linear(32, 32), torch.nn.Tanh())

    def forward(self, features, descriptor):
        gain = (1.+.6*self.gates(descriptor))[:, :, None, None]
        for i, layer in enumerate(self.local):
            features = layer(features)
            if i == 1:
                features = features*gain[:, :16]
            if i == 5:
                features = features*gain[:, 16:]
        return features


def crops(data, rng, count):
    """Sample two eyes, nose and mouth from the same exposure, in order."""
    tiles = []
    indices = rng.integers(0, len(data), count)
    for n in indices:
        for cx, cy, rx in ((193, 240, 30), (319, 240, 30), (256, 312, 24), (256, 371, 45)):
            x = cx-24+rng.integers(-rx, rx+1)
            y = cy-24+rng.integers(-16, 17)
            tiles.append(data[n, :, y:y+48, x:x+48])
    return np.stack(tiles), np.repeat(indices, 4)


def train(data, steps=1000):
    torch.manual_seed(972)
    rng = np.random.default_rng(972)
    descriptors = torch.tensor(np.stack([context(q[0]) for q in data]))
    net = Conditioned().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        batch, ids = crops(data, rng, 3)
        batch = torch.tensor(batch, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        features = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        y = x+32.*torch.tanh(net(features, descriptors[ids]))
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
    descriptor = torch.randn(1, 176)
    with torch.no_grad():
        predicted = model(probe, descriptor).numpy()
    np.savez('model.npz', probe=probe.numpy(), descriptor=descriptor.numpy(), predicted=predicted,
             **{k: v.detach().numpy() for k, v in model.state_dict().items()})
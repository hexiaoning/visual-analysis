"""Training only. Dense multi-hypothesis prediction from real exposure patches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def network():
    layers = []
    for i, dilation in enumerate([1, 2, 3, 2, 1]):
        layers.append(nn.Conv2d(1 if i == 0 else 16, 5 if i == 4 else 16,
                                3, padding=dilation, dilation=dilation))
        if i < 4:
            layers.append(nn.LeakyReLU(.15))
    return nn.Sequential(*layers)


def loss(output, truth):
    # Score all five outputs jointly across three bands. The first head
    # represents the common estimate, the others compete for each short frame.
    z = torch.cat((output, truth), dim=1)
    cost = 0.
    for kernel, weight in [(3, .35), (5, .4), (9, .25)]:
        smooth = F.avg_pool2d(z, kernel, 1, kernel//2)
        band = (z-smooth)[:, :, 10:-10, 10:-10].flatten(2)
        z = smooth
        a, b = band[:, :5], band[:, 5:]
        energy = a.square().sum(2, keepdim=True)+b.square().sum(2)[:, None]
        cost = cost+weight*(1.-2.*(a@b.transpose(1, 2))/(energy+1.))
    return .35*cost[:, 0].mean()+.55*cost[:, 1:].min(1).values.mean()+.10*cost[:, 1:].mean()


def load_samples(folder):
    examples = []
    for i in range(1, 99):
        p = folder/f'teach{i}.npz'
        if hashlib.sha256(p.read_bytes()).hexdigest() != json.loads(p.with_suffix('.json').read_text())['sha']:
            raise ValueError("Changed sample")
        with np.load(p) as sample:
            gray = np.rint(sample['x'].astype('f')@np.float32([.114, .587, .299]))
            examples.append(np.concatenate([gray[None], sample['refs']]).astype('uint8'))
    return np.stack(examples)


def train(data, steps=800):
    torch.manual_seed(972)
    rng = np.random.default_rng(972)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        batch = np.stack([data[n, :, y:y+48, x:x+48] for n, y, x in
                          rng.integers([0, 160, 106], [len(data), 375, 365], (12, 3))])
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
"""Fit paired temporal residuals at half resolution on real long exposures."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples, network


def loss(output, truth):
    """Select a single direction and time order per crop, across both bands."""
    if output.shape != truth.shape or output.ndim != 4 or output.shape[1] != 4:
        raise ValueError("Expected four endpoint maps per example")
    y = torch.cat([output, truth], 1)
    score = 0.
    for kernel, weight in [(3, .4), (7, .6)]:
        low = F.avg_pool2d(y, kernel, 1, kernel//2)
        band = (y-low)[:, :, 10:-10, 10:-10].flatten(2)
        y = low
        p, t = band[:, :4], band[:, 4:]
        # Pair 0/1 and 2/3 each predict the two outside short exposures.
        pred = p.reshape(len(p), 2, 2, -1)
        outer = t[:, None, [0, 3]]
        delta = .5*(pred[:, :, 1]-pred[:, :, 0])
        target = .5*(outer[:, :, 1]-outer[:, :, 0])
        cross = 2.*(delta*target).mean(-1)
        norm = delta.square().mean(-1)+target.square().mean(-1)+.3
        signed = cross/norm
        agree = 2.*(pred@outer.transpose(-1, -2))
        energy = pred.square().sum(-1)[..., None]+outer.square().sum(-1)[:, :, None]+1.
        mat = agree/energy
        forward = .5*(mat[:, :, 0, 0]+mat[:, :, 1, 1])
        reverse = .5*(mat[:, :, 0, 1]+mat[:, :, 1, 0])
        score = score+weight*torch.stack([.55*forward+.45*signed,
                                         .55*reverse-.45*signed], 2)
    best = score.max(2).values
    return 1.-.75*best.max(1).values.mean()-.25*best.mean()


def train(data, steps=750):
    torch.manual_seed(973)
    rng = np.random.default_rng(973)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    for i in range(steps):
        batch = np.stack([data[n, :, y:y+96, x:x+96] for n, y, x in
                          rng.integers([0, 132, 96], [len(data), 340, 318], (10, 3))])
        batch = F.avg_pool2d(torch.tensor(batch, dtype=torch.float32), 2, 2)
        x = batch[:, :1]
        features = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        value = 40.*torch.tanh(net(features))
        y = x+value[:, :1]+value[:, 1:]
        error = loss(y, batch[:, 1:])+.000025*value.square().mean()
        opt.zero_grad()
        error.backward()
        opt.step()
        if i%100 == 0 or i == steps-1:
            print(i, float(error.detach()), flush=True)
        if i == steps*3//4:
            opt.param_groups[0]['lr'] = .0004
    return net


if __name__ == '__main__':
    torch.set_num_threads(2)
    model = train(load_samples(Path.cwd())).eval()
    probe = torch.randn(1, 1, 48, 48)
    with torch.no_grad():
        predicted = model(probe).numpy()
    np.savez('motion.npz', probe=probe.numpy(), predicted=predicted,
             **{k: v.detach().numpy() for k, v in model.state_dict().items()})
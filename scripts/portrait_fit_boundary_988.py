"""Train shared face hypotheses at two resolutions with signed boundary supervision."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_coherent_974 import concordance, shared_loss
from portrait_fit_patch_972 import load_samples
from portrait_fit_polyphase_976 import network, predict


def boundary_score(stack):
    """Compare orientation and strength of transitions, including dark-to-light sign."""
    if stack.ndim != 4 or stack.shape[1:] != (9, 64, 64):
        raise ValueError("Expected five estimates and four targets")
    scores = []
    for kernel in (3, 7):
        y = F.avg_pool2d(stack, kernel, 1, kernel//2)
        gx = y[:, :, 12:-12:2, 13:-11:2]-y[:, :, 12:-12:2, 11:-13:2]
        gy = y[:, :, 13:-11:2, 12:-12:2]-y[:, :, 11:-13:2, 12:-12:2]
        features = torch.cat((gx.flatten(2), gy.flatten(2)), dim=2)
        scores.append(concordance(features[:, :5], features[:, 5:]))
    # The tighter scale should not be sacrificed to fit a broad halo.
    return .5*scores[0]+.25*scores[1]+.25*torch.minimum(*scores)


def objective(y, truth):
    z = torch.cat([y, truth], 1)
    score = .65*boundary_score(z)
    relative = 0.
    for kernel, weight in ((3, .45), (5, .55)):
        low = F.avg_pool2d(z, kernel, 1, kernel//2)
        band = (z-low)[:, :, 12:-12, 12:-12].flatten(2)
        z = low
        a, b = band[:, :5], band[:, 5:]
        score = score+.35*weight*concordance(a, b)
        relative = relative+weight*concordance(a[:, 1:]-a[:, 1:].mean(1, keepdim=True),
                                              b-b.mean(1, keepdim=True))
    return shared_loss(score, relative)


def batch(data, rng, scale):
    if scale not in (1, 2):
        raise ValueError("Expected full or half resolution")
    tiles = []
    h = 32*scale
    for i in rng.integers(len(data), size=2):
        for cx, cy in ((192, 236), (320, 236), (256, 312), (256, 372)):
            x, y = (cx, cy)+rng.integers(-18, 19, size=2)
            tiles.append(data[i, :, y-h:y+h, x-h:x+h])
    z = torch.tensor(np.stack(tiles), dtype=torch.float32)
    if scale == 2:
        z = F.avg_pool2d(z, 2)
    if rng.random() < .5:
        z = z.flip(-1)
    return z.contiguous(memory_format=torch.channels_last)


def train(data, steps=1000):
    torch.manual_seed(988)
    rng = np.random.default_rng(988)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        samples = batch(data, rng, 1 if i % 3 == 0 else 2)
        x = samples[:, :1]
        centered = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        residual = 48.*torch.tanh(predict(net, centered))
        loss = objective(x+residual, samples[:, 1:])+.000025*residual.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 3*steps//4:
            opt.param_groups[0]['lr'] = .0005
        if i % 100 == 0 or i == steps-1:
            print(i, loss.item(), flush=True)
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(2)
    net = train(load_samples(Path.cwd()))
    probe = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        np.savez("model.npz", probe=probe.numpy(), predicted=predict(net, probe).numpy(),
                 **{k: v.detach().numpy() for k, v in net.state_dict().items()})
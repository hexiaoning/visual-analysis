"""Set supervision with a shared worst-view assignment across facial regions."""
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import network, load_samples
from portrait_fit_coherent_974 import crops, concordance

ORDERS = tuple(permutations(range(4)))


def coverage(similarity):
    """Score four proposals against four views under every bijection."""
    if similarity.ndim != 3 or similarity.shape[1:] != (4, 4):
        raise ValueError("Expected a batch of four-by-four scores")
    order = torch.as_tensor(ORDERS, device=similarity.device)
    diagonal = similarity[:, torch.arange(4, device=order.device), order]
    balanced = .55*diagonal.mean(-1)+.45*diagonal.amin(-1)
    return balanced.amax(1)


def objective(proposed, reference):
    if (proposed.ndim != 4 or proposed.shape[1:] != (5, 48, 48)
            or proposed.shape[0] % 4 or reference.shape != proposed[:, 1:].shape):
        raise ValueError("Expected four regions per face")
    stack = torch.cat((proposed, reference), 1)
    common, relative = 0., 0.
    for kernel, weight in ((3, .4), (5, .4), (9, .2)):
        low = F.avg_pool2d(stack, kernel, 1, kernel//2)
        band = (stack-low)[:, :, 10:-10, 10:-10].flatten(2)
        stack = low
        a, b = band[:, :5], band[:, 5:]
        common = common+weight*concordance(a, b)
        delta = a[:, 1:]-a[:, 1:].mean(1, keepdim=True)
        relative = relative+weight*concordance(delta, b-b.mean(1, keepdim=True))
    scores = common.reshape(-1, 4, 5, 4).mean(1)
    joint = .75*scores[:, 1:]+.25*relative.reshape(-1, 4, 4, 4).mean(1)
    best = scores[:, 1:].amax(1)
    return 1.-(.20*scores[:, 0].mean()+.55*coverage(joint).mean()
               +.15*best.mean()+.10*best.amin(1).mean())


def train(data, steps=1000):
    torch.manual_seed(985)
    rng = np.random.default_rng(985)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        tiles = crops(data, rng, 3)
        batch = torch.tensor(tiles, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        residual = 32.*torch.tanh(net((x-F.avg_pool2d(x, 15, 1, 7))/16.))
        cost = objective(x+residual, batch[:, 1:])+.00005*residual.square().mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        if i == steps*3//4:
            opt.param_groups[0]['lr'] = .0005
        if i % 100 == 0 or i == steps-1:
            print(i, float(cost.detach()), flush=True)
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(2)
    net = train(load_samples(Path.cwd()))
    probe = torch.randn(1, 1, 48, 48)
    with torch.no_grad():
        np.savez("model.npz", probe=probe.numpy(), predicted=net(probe).numpy(),
                 **{k: v.detach().numpy() for k, v in net.state_dict().items()})
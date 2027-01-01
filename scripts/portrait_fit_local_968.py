"""Training only. Learn two local signed fields without knowing time order."""
import sys

import numpy as np
import torch


def objective(g, w):
    # Half the first-to-last difference. One time reversal for the entire face.
    cross = .5*(g[..., 4:12, 15]-g[..., 4:12, 12])
    ref = .25*(g[..., 15, 15]+g[..., 12, 12]-2.*g[..., 12, 15])
    pred = w[:, :, None]@g[..., 4:12, 4:12]
    norm = (pred*w[:, :, None]).sum(-1).clamp_min(.02)
    dot = (cross[..., None, :]*w[:, :, None]).sum(-1)
    target = ref[..., None].clamp_min(.02)
    score = .65*2.*dot/(norm+target)+.35*dot/(norm*target).sqrt()
    local = (score*score.new_tensor([.05, .15, .5, .3])[None, None, :, None]).sum(2)
    full = local.mean(1).abs()
    return 1.-.6*full.max(1).values.mean()-.2*full.mean()-.2*local.abs().mean()


def train(x, g, steps=360):
    if (x.shape != (len(x), 4, 20) or g.shape != (len(x), 4, 4, 16, 16)
            or not len(x) or not np.isfinite(g).all() or not np.isfinite(x).all()):
        raise ValueError("Invalid local training statistics")
    mean = x.mean((0, 1))
    scale = np.maximum(x.std((0, 1)), .04)
    z = torch.tensor(np.clip((x-mean)/scale, -3., 3.), dtype=torch.float32)
    g = torch.tensor(g, dtype=torch.float32)
    limits = torch.tensor([3.]*4+[4.]*4)
    bias = torch.zeros((2, 8))
    bias[0, 0] = bias[1, 1] = .4
    bias.requires_grad_()
    weight = torch.zeros((20, 2, 8), requires_grad=True)
    opt = torch.optim.Adam([bias, weight], lr=.008)
    for i in range(steps):
        opt.zero_grad()
        w = limits*torch.tanh(bias+torch.einsum('nri,ijk->nrjk', z, weight))
        loss = objective(g, w)+.012*weight.square().sum()+.0005*bias.square().sum()
        if i in (0, steps-1):
            print(i, float(loss.detach()), flush=True)
        loss.backward()
        opt.step()
    return dict(mean=mean, scale=scale, bias=bias.detach().numpy(),
                weight=weight.detach().numpy(), limits=limits.numpy())


if __name__ == '__main__':
    torch.set_num_threads(1)
    with np.load(sys.argv[1]) as data:
        np.savez(sys.argv[2], **train(data['x'], data['g']))
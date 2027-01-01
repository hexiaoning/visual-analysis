"""Training only: set loss for full-image linear mixtures in a feature Gram space."""
from itertools import permutations
import sys

import numpy as np
import torch


def dispersion(gram):
    """Mean squared distance to the centroid in each feature band."""
    return (gram.diagonal(dim1=-2, dim2=-1).mean(-1)-gram.mean((-1, -2))).clamp_min(0.)


def spread_loss(predicted, target):
    # The floor keeps nearly static faces from dominating the loss.
    floor = .03*target.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1.e-5)
    return torch.abs(torch.log((dispersion(predicted)+floor)/(dispersion(target)+floor))).mean()


def objective(matrix, params, assignments, spread=False):
    # First 12 rows are basis signals. Last 4 are training targets.
    w = torch.cat([torch.ones_like(params[:, :, :1]), params], 2)
    cross = w[:, None]@matrix[:, :, :12]
    norm = (cross[:, :, :, :12]*w[:, None]).sum(-1).clamp_min(1.e-5)[..., None]
    target = matrix[:, :, 12:, 12:].diagonal(dim1=-2, dim2=-1).clamp_min(1.e-5)[:, :, None]
    dot = cross[..., 12:]
    concordance = 2.*dot/(norm+target)
    corr = dot/(norm*target).sqrt()
    size = .5*torch.abs(torch.log(norm/target))
    cost = ((1.-concordance[:, :3]).mean(1)+.7*(1.-corr[:, 3])
            +.3*torch.relu(size[:, :2]-.35).mean(1))
    matched = (cost.flatten(1)@assignments.T).min(1).values
    nearest = cost.min(1).values.mean(1)
    loss = (.4*matched+.6*nearest).mean()
    if spread:
        predicted = cross[..., :12]@w[:, None].transpose(-2, -1)
        loss = loss+.18*spread_loss(predicted, matrix[:, :, 12:, 12:])
    return loss


def train(x, g, steps=450, spread=False):
    if (g.shape != (len(x), 4, 16, 16) or x.shape != (len(x), 14)
            or not len(x) or not np.isfinite(g).all() or not np.isfinite(x).all()):
        raise ValueError("Invalid training statistics")
    torch.manual_seed(966)
    g = torch.as_tensor(g, dtype=torch.float32)
    mean, scale = x.mean(0), np.maximum(x.std(0), .03)
    z = torch.tensor(np.clip((x-mean)/scale, -3., 3.), dtype=torch.float32)
    bias = torch.zeros((4, 11))
    bias[:, 1] = .25
    bias[[0, 1], 3] = torch.tensor([-.6, .6])
    bias[[2, 3], 5] = torch.tensor([-.6, .6])
    bias.requires_grad_()
    weight = torch.zeros((14, 4, 11), requires_grad=True)
    limits = torch.tensor([1., 2., .85]+[1.25, 1.]*4)
    if spread:
        limits[3:] *= 3.
    opt = torch.optim.Adam([bias, weight], lr=.018)
    assignment = torch.stack([torch.eye(4)[list(p)].flatten()/4 for p in permutations(range(4))])
    for i in range(steps):
        opt.zero_grad()
        pred = limits*torch.tanh(bias+torch.einsum('ni,ijk->njk', z, weight))
        loss = objective(g, pred, assignment, spread)+.006*weight.square().sum()+.0004*bias.square().sum()
        if i in (0, steps-1):
            print(i, float(loss.detach()), flush=True)
        loss.backward()
        opt.step()
    return dict(mean=mean, scale=scale, bias=bias.detach().numpy(),
                weight=weight.detach().numpy(), limits=limits.numpy())


if __name__ == '__main__':
    torch.set_num_threads(1)
    with np.load(sys.argv[1]) as data:
        np.savez(sys.argv[2], **train(data['x'], data['g'], spread='--spread' in sys.argv[3:]))
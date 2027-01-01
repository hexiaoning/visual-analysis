"""Learn signed endpoint texture directly, with a common direction for all parts."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples


def network():
    layers = []
    for j, dilation in enumerate((1, 2, 3, 2, 1)):
        layers.append(nn.Conv2d(6 if not j else 24, 4 if j == 4 else 24,
                                3, padding=dilation, dilation=dilation))
        if j < 4:
            layers.append(nn.LeakyReLU(.15))
    return nn.Sequential(*layers)


def endpoints(net, x, flow):
    """Positive field maps the early frame to the late frame."""
    if x.ndim != 4 or x.shape[1] != 1 or flow.shape != (len(x), 2, *x.shape[2:]):
        raise ValueError('Expected grayscale crops and a two-component displacement')
    features = F.pixel_unshuffle((x-F.avg_pool2d(x, 15, 1, 7))/16., 2)
    d = F.avg_pool2d(flow, 2).clamp(-12., 12.)/4.
    both = torch.cat((torch.cat((features, -d), 1), torch.cat((features, d), 1)))
    delta = 56.*torch.tanh(F.pixel_shuffle(net(both), 2))
    return x+torch.cat(delta.chunk(2), 1)


def loss(pred, truth):
    z = torch.cat((pred, truth), 1)
    total = 0.
    for width, weight in ((3, .25), (5, .35), (11, .4)):
        low = F.avg_pool2d(z, width, 1, width//2)
        layer = (z-low)[:, :, 12:-12, 12:-12].flatten(2)
        a, b = layer.chunk(2, dim=1)

        def distance(p, q):
            return ((p-q).square().mean(-1)/(p.square().mean(-1)+q.square().mean(-1)+.25)).mean()

        total = total+weight*(.7*distance(a, b)+.3*distance(a[:, 1]-a[:, 0], b[:, 1]-b[:, 0]))
        z = low
    return total+.006*(pred-truth).abs().mean()


def train(data, fields, steps=1200):
    torch.manual_seed(1018)
    rng = np.random.default_rng(1018)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    fields = F.interpolate(torch.tensor(fields).permute(0, 3, 1, 2), (512, 512),
                           mode='bilinear', align_corners=False)
    for step in range(steps):
        tiles, moves = [], []
        for j in rng.integers(len(data), size=2):
            for cx, cy in ((192, 236), (320, 236), (256, 312), (256, 372)):
                x, y = (cx-32, cy-32)+rng.integers(-20, 21, 2)
                tiles.append(data[j, [0, 1, 4], y:y+64, x:x+64])
                moves.append(fields[j, :, y:y+64, x:x+64])
        batch = torch.tensor(np.stack(tiles), dtype=torch.float32)
        flow = torch.stack(moves)
        if rng.random() < .5:
            batch, flow = batch.flip(-1), flow.flip(-1)
            flow[:, 0] *= -1
        flow *= float(rng.uniform(.7, 1.3))
        predicted = endpoints(net, batch[:, :1], flow)
        error = loss(predicted, batch[:, 1:])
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
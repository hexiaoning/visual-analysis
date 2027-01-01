"""Learn a set of four aligned portraits by one-to-one texture assignment."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_joint_shutter_1021 import load, network, predict

ASSIGN = torch.eye(4)[torch.tensor(list(permutations(range(4))))].reshape(24, 16)/4


def match(scores):
    if scores.shape[-2:] != (4, 4):
        raise ValueError('Expected four slots and four references')
    return (scores.flatten(-2)@ASSIGN.to(scores).T).max(-1).values


def objective(pred, truth, valid):
    if pred.shape != truth.shape or len(pred) % 4 or pred.shape[1] != 4:
        raise ValueError('Expected groups of two eyes, nose and mouth')
    z = torch.cat((pred, truth), 1)
    mask = (1.-F.max_pool2d(1.-valid, 11, 1, 5))[:, :, 11:-11, 11:-11].flatten(2)
    score = 0.
    spread = 0.
    for width, weight in ((3, .25), (5, .35), (5, .4)):
        low = F.avg_pool2d(z, width, 1, width//2)
        bands = (z-low)[:, :, 11:-11, 11:-11].flatten(2)*mask
        a, b = bands.chunk(2, 1)
        ea = a.square().sum(2)[:, :, None]
        eb = b.square().sum(2)[:, None]
        score = score+weight*2.*(a@b.transpose(1, 2))/(ea+eb+50.)
        # Match observed within-set dispersion. A static region should stay static.
        va, vb = [x.var(1, unbiased=False) for x in (a, b)]
        spread = spread+weight*((torch.sqrt(va+.1)-torch.sqrt(vb+.1)).square().sum(1)/
                              (va.sum(1)+vb.sum(1)+50.)).mean()
        z = low
    group = score.reshape(-1, 4, 4, 4)
    global_score = group.mean(1)
    eyes, lower = group[:, :2].mean(1), group[:, 2:].mean(1)
    return (1.-.45*match(global_score).mean()-.15*(match(eyes)+match(lower)).mean()
            -.25*global_score.max(1).values.mean()+.24*spread)


def train(data, steps=520):
    torch.manual_seed(1025)
    rng = np.random.default_rng(1025)
    net = network()
    net[-1] = torch.nn.Conv2d(24, 16, 3, padding=1)
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        tiles = []
        r = 32 if step % 2 else 64
        for j in rng.integers(len(data), size=2):
            for cx, cy in ((192, 236), (320, 236), (256, 312), (256, 372)):
                x, y = (cx, cy)+rng.integers(-20, 21, 2)
                tiles.append(data[j, :, y-r:y+r, x-r:x+r])
        z = torch.tensor(np.stack(tiles), dtype=torch.float32)
        if r == 64:
            z = F.avg_pool2d(z, 2)
        if rng.random() < .5:
            z = z.flip(-1)
        out = predict(net, z[:, :2].contiguous(memory_format=torch.channels_last))
        loss = objective(out, z[:, 2:6], (z[:, 6:] == 1).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 400:
            opt.param_groups[0]['lr'] = .0005
    return net.eval()


if __name__ == '__main__':
    torch.set_num_threads(2)
    rows = json.loads(Path('train.json').read_text())
    for k in (9, 8, 10, 0):
        sub = [r for r in rows if r['clip'] in (8, 9, 10) and r['clip'] != k]
        net = train(np.stack([load(r) for r in sub]))
        x = torch.rand(1, 2, 64, 64)*255.
        with torch.no_grad():
            np.savez(f'net{k}.npz', clips=[r['clip'] for r in sub], probe=x.numpy(),
                     expected=predict(net, x).numpy(), **{n: v.numpy() for n, v in net.state_dict().items()})
        print(k, len(sub), flush=True)
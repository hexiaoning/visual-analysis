"""Fit a shared exposure decoder from the observation and its own generated prior."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def network():
    layers = []
    for j, d in enumerate((1, 2, 3, 2, 1)):
        layers.append(nn.Conv2d(8 if j == 0 else 24, 12 if j == 4 else 24,
                                3, padding=d, dilation=d))
        if j < 4:
            layers.append(nn.LeakyReLU(.15))
    return nn.Sequential(*layers)


def predict(net, inputs):
    x = (inputs-F.avg_pool2d(inputs, 15, 1, 7))/16.
    outputs = F.pixel_shuffle(net(F.pixel_unshuffle(x, 2)), 2)
    return inputs[:, :1]+48.*torch.tanh(outputs)


def objective(pred, truth, mask):
    """One endpoint permutation for both eyes, nose and lips together."""
    if len(pred) % 4 or pred.shape[1] != 3 or truth.shape[1] != 4:
        raise ValueError("Incomplete regions or shutter sequence")
    z = torch.cat((pred, truth), 1)
    # The compared bands use a cumulative five-pixel halo.
    keep = (1.-F.max_pool2d(1.-mask, 11, 1, 5))[:, :, 11:-11, 11:-11].flatten(2)

    def agree(x, y):
        a = x.square().sum(2)[:, :, None]
        b = y.square().sum(2)[:, None]
        return 2.*(x@y.transpose(1, 2))/(a+b+50.)

    score, diff = 0., 0.
    for width, weight in ((3, .25), (5, .35), (5, .4)):
        blur = F.avg_pool2d(z, width, 1, width//2)
        bands = (z-blur)[:, :, 11:-11, 11:-11].flatten(2)*keep
        a, b = bands[:, :3], bands[:, 3:]
        score = score+weight*agree(a, b)
        diff = diff+weight*agree(a[:, :1]-a[:, 2:], b[:, :1]-b[:, 3:])
        z = blur
    s = score.reshape(-1, 4, 3, 4).mean(1)
    v = diff.reshape(-1, 4).mean(1)
    forward = (s[:, 0, 0]+s[:, 2, 3]+v)/3.
    reverse = (s[:, 0, 3]+s[:, 2, 0]-v)/3.
    return 1.-.3*s[:, 1].mean()-.25*s.max(1).values.mean()-.45*torch.maximum(forward, reverse).mean()


def load(record):
    p = Path(f"train{record['i']}.npy")
    if hashlib.sha256(p.read_bytes()).hexdigest() != record['sha']:
        raise ValueError('Unexpected training data')
    return np.load(p)


def train(data, steps=650):
    torch.manual_seed(1021)
    rng = np.random.default_rng(1021)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        half = step % 2 == 0
        r = 64 if half else 32
        tiles = []
        for j in rng.integers(len(data), size=2):
            for cx, cy in ((192, 236), (320, 236), (256, 312), (256, 372)):
                x, y = (cx, cy)+rng.integers(-21, 22, 2)
                tiles.append(data[j, :, y-r:y+r, x-r:x+r])
        z = torch.tensor(np.stack(tiles), dtype=torch.float32)
        if half:
            z = F.avg_pool2d(z, 2)
        if rng.random() < .5:
            z = z.flip(-1)
        out = predict(net, z[:, :2].contiguous(memory_format=torch.channels_last))
        loss = objective(out, z[:, 2:6], (z[:, 6:] == 1).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 500:
            opt.param_groups[0]['lr'] = .0005
    return net.eval()


if __name__ == '__main__':
    torch.set_num_threads(2)
    rows = json.loads(Path('train.json').read_text())
    for fold in (0, 8, 9, 10):
        fit = [q for q in rows if q['clip'] in (8, 9, 10) and q['clip'] != fold]
        net = train(np.stack([load(q) for q in fit]))
        probe = torch.rand(1, 2, 64, 64)*255.
        with torch.no_grad():
            np.savez(f'net{fold}.npz', clips=[q['clip'] for q in fit], probe=probe.numpy(),
                     expected=predict(net, probe).numpy(), **{k: v.numpy() for k, v in net.state_dict().items()})
        print(fold, len(fit), flush=True)
"""Train a native pixel predictor without prior generation or alignment at inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_joint_shutter_1021 import network, predict


def loss(pred, target):
    if pred.shape[1] != 3 or target.shape[1] != 4 or pred.shape[0] != target.shape[0]:
        raise ValueError('Expected three predictions and four target times')
    z = torch.cat([pred, target], 1)
    scores = []
    for width in (3, 5, 7):
        low = F.avg_pool2d(z, width, 1, width//2)
        signal = (z-low)[:, :, 12:-12, 12:-12].flatten(2)
        a, b = signal[:, :3], signal[:, 3:]
        ea = a.square().mean(2)[:, :, None]
        eb = b.square().mean(2)[:, None]
        dot = (a@b.transpose(1, 2))/a.shape[-1]
        similarity = 2*dot/(ea+eb+.25)
        energy = ((ea+1.).log()-(eb+1.).log()).abs()
        scores.append(similarity-.1*energy)
        z = low
    s = torch.stack(scores).mean(0)
    direct = s[:, 0, 0]+s[:, 2, 3]
    reverse = s[:, 2, 0]+s[:, 0, 3]
    return 1.-.35*s[:, 1, 1:3].mean()-.35*s.max(1).values.mean()-.15*torch.maximum(direct, reverse).mean()


def train(data, steps=1200):
    rng = np.random.default_rng(1023)
    torch.manual_seed(1023)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        samples = []
        for k in rng.integers(len(data), size=6):
            y, x = rng.integers(55, 330, size=2)
            tile = data[k, :, y:y+64, x:x+64]
            samples.append(np.rot90(tile, rng.integers(4), (1, 2)))
        z = torch.tensor(np.stack(samples), dtype=torch.float32)
        if rng.random() < .5:
            z = z.flip(-1)
        obs = z[:, :1]
        band = obs-F.avg_pool2d(obs, 3, 1, 1)
        x = torch.cat([obs, 3*band], 1).contiguous(memory_format=torch.channels_last)
        value = loss(predict(net, x), z[:, 1:])
        opt.zero_grad()
        value.backward()
        opt.step()
        if step == 920:
            opt.param_groups[0]['lr'] = .0004
        if step % 200 == 0:
            print(step, float(value.detach()), flush=True)
    return net.eval()


if __name__ == '__main__':
    torch.set_num_threads(2)
    records = json.loads(Path('train.json').read_text())
    tiles = []
    for row in records:
        p = Path(row['file'])
        if row['clip'] not in (0, 2, 3, 4, 5, 6) or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha']:
            raise ValueError('Unexpected training source')
        tiles.append(np.load(p))
    model = train(np.stack(tiles))
    probe = torch.rand(1, 2, 64, 64)*255.
    with torch.no_grad():
        np.savez('net.npz', probe=probe.numpy(), expected=predict(model, probe).numpy(),
                 **{k: v.numpy() for k, v in model.state_dict().items()})
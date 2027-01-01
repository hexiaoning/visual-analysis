"""Cross-video shutter estimation with joint spatial and contrast supervision."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_joint_shutter_1021 import network, predict
from portrait_fit_before_warp_1023 import loss as texture_loss


def inputs(obs):
    band = obs-F.avg_pool2d(obs, 5, 1, 2)
    scale = torch.sqrt(4.+F.avg_pool2d(band.square(), 9, 1, 4))
    return torch.cat([obs, 12.*band/scale], 1).contiguous(memory_format=torch.channels_last)


def objective(pred, target):
    base = texture_loss(pred, target)
    z = F.avg_pool2d(torch.cat((pred, target), 1), 3, 1, 1)[:, :, 12:-12, 12:-12]
    grad = torch.cat([torch.diff(z, dim=j).flatten(2) for j in (2, 3)], 2)
    u = F.normalize(grad, dim=2)
    score = u[:, :3]@u[:, 3:].transpose(1, 2)
    # The order is ambiguous. Encourage the complete gradient change, not a brightness offset.
    change = F.cosine_similarity(grad[:, 0]-grad[:, 2], grad[:, 3]-grad[:, 6], dim=1)
    forward = score[:, 0, 0]+score[:, 2, 3]+change
    backward = score[:, 0, 3]+score[:, 2, 0]-change
    return .60*base+.4-.10*torch.maximum(forward, backward).mean()-.10*score.max(1).values.mean()


def train(data, weights, steps=700):
    torch.manual_seed(1024)
    rng = np.random.default_rng(1024)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        samples = []
        for k in rng.choice(len(data), 5, p=weights/weights.sum()):
            y, x = rng.integers(54, 330, size=2)
            tile = data[k, :, y:y+64, x:x+64]
            samples.append(np.rot90(tile, rng.integers(4), (1, 2)))
        z = torch.tensor(np.stack(samples), dtype=torch.float32)
        if rng.random() < .5:
            z = z.flip(-1)
        value = objective(predict(net, inputs(z[:, :1])), z[:, 1:])
        opt.zero_grad()
        value.backward()
        opt.step()
        if step == 520:
            opt.param_groups[0]['lr'] = .0004
    return net.eval()


def subset(records, held):
    if held not in (0, 8, 9, 10):
        raise ValueError("Unknown evaluation split")
    return [r for r in records if r['clip'] not in (1, 7, held) or (held == 0 and r['clip'] == 0)]


if __name__ == '__main__':
    torch.set_num_threads(2)
    records = json.loads(Path('train.json').read_text())
    for held in (9, 8, 10, 0):
        tiles, weights = [], []
        selected = subset(records, held)
        for r in selected:
            p = Path(r['file'])
            if hashlib.sha256(p.read_bytes()).hexdigest() != r['sha']:
                raise ValueError('Unexpected training data')
            tiles.append(np.load(p))
            weights.append(1.+min(5., r['speed']/2.)+4.*max(0., 1.-r['ratio']))
        model = train(np.stack(tiles), np.asarray(weights))
        probe = inputs(torch.rand(1, 1, 64, 64)*255.)
        with torch.no_grad():
            np.savez(f'net{held}.npz', clips=[r['clip']for r in selected], probe=probe.numpy(),
                     expected=predict(model, probe).numpy(), **{k: v.numpy() for k, v in model.state_dict().items()})
        print(held, len(tiles), flush=True)
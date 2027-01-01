"""Cross-video training of a common correction and two ordered residual fields."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def network():
    return nn.Sequential(nn.Conv2d(56, 32, 1), nn.LeakyReLU(.1),
                         nn.Conv2d(32, 32, 3, padding=1), nn.LeakyReLU(.1),
                         nn.Conv2d(32, 24, 3, padding=2, dilation=2), nn.LeakyReLU(.1),
                         nn.Conv2d(24, 4, 3, padding=1))


def objective(output, truth, valid=None):
    # A single order per image prevents independently reversing the eyes and mouth.
    center, change = (12.*torch.tanh(output)).chunk(2, dim=1)
    if valid is None:
        valid = torch.ones_like(center[:, :1])
    if valid.shape != center[:, :1].shape:
        raise ValueError("Invalid support shape")
    delta = truth[:, -1]-truth[:, 0]
    signs = torch.sign((delta*change*valid).flatten(1).sum(1)).view(-1, 1, 1, 1)
    target = .5*delta*torch.where(signs == 0, 1., signs)
    a = F.smooth_l1_loss(center, truth.mean(1), beta=2., reduction='none')
    b = F.smooth_l1_loss(change, target, beta=2., reduction='none')
    return ((a+b)*valid).sum()/(2.*valid.sum().clamp_min(1.))


def train(samples, steps=450):
    torch.manual_seed(1020)
    model = network().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    data, targets, valid = [torch.tensor(np.stack(items), dtype=torch.float32)
                     for items in zip(*samples)]
    for step in range(steps):
        idx = torch.randint(len(data), (5,))
        x, y = data[idx, :, 18:56, 10:54], targets[idx, :, :, 18:56, 10:54]
        out = model(x.contiguous(memory_format=torch.channels_last))
        err = objective(out[:, :, 4:-4, 4:-4], y[:, :, :, 4:-4, 4:-4], valid[idx, None, 22:52, 14:50])
        optimizer.zero_grad()
        err.backward()
        optimizer.step()
        if step == 340:
            optimizer.param_groups[0]['lr'] = .0005
    return model.eval()


def sample(m):
    def read(name, key, field):
        path = Path(f"{name}{m['i']}.npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != m[key]:
            raise ValueError('Changed sample')
        with np.load(path) as z:
            return z[field]
    return read('obs', 'sha', 'x'), read('train', 'target', 'y').transpose(0, 3, 1, 2), np.load(f"valid{m['i']}.npy")


if __name__ == '__main__':
    torch.set_num_threads(2)
    entries = json.loads(Path('manifest.json').read_text())
    for held in (8, 9, 10, 0):
        fit = [m for m in entries if m['clip'] >= 8 and m['clip'] != held]
        model = train([sample(m) for m in fit])
        x = torch.randn(1, 56, 64, 64)
        with torch.no_grad():
            np.savez(f'masked{held}.npz', fit=[m['clip'] for m in fit],
                     probe=x.numpy(), output=model(x).numpy(),
                     **{k: v.numpy() for k, v in model.state_dict().items()})
        print(held, len(fit), flush=True)
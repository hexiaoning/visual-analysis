"""Training only: native-grid portrait hypotheses with joint texture/shape loss."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def network():
    layers = []
    for i, d in enumerate((1, 2, 4, 2, 1)):
        layers.append(nn.Conv2d(12 if i else 1, 12 if i < 4 else 4, 3,
                                dilation=d, padding=d))
        if i < 4:
            layers.append(nn.LeakyReLU(.1))
    return nn.Sequential(*layers)


def concordance(x):
    a, b = x.flatten(2).split(4, 1)
    aa = a.square().mean(2, keepdim=True)
    bb = b.square().mean(2).unsqueeze(1)
    cross = torch.bmm(a, b.transpose(1, 2))/a.shape[2]
    return 2*cross/(aa+bb+.001), torch.abs(torch.log((aa+.04)/(bb+.04)))


def joint(y, ref):
    if y.shape != ref.shape or y.ndim != 4 or y.shape[1] != 4:
        raise ValueError("Expected matching batches of four frames")
    z = torch.cat((y, ref), 1)
    low = F.avg_pool2d(z, 3, 1, 1)
    broad = F.avg_pool2d(low, 5, 1, 2)
    def crop(t):
        return t[:, :, 11:-11, 11:-11]
    high, eh = concordance(crop(z-low))
    mid, em = concordance(crop(low-broad))
    gx = low[:, :, 11:-11, 12:-10]-low[:, :, 11:-11, 10:-12]
    gy = low[:, :, 12:-10, 11:-11]-low[:, :, 10:-12, 11:-11]
    shape, _ = concordance(torch.cat((gx, gy), 2))
    margins = torch.stack((shape-.55, mid-.35, high-.20, .47-.5*eh, .47-.5*em))
    return .65*margins.amin(0)+.35*margins.mean(0)


def loss(pred, target):
    scores = joint(pred, target)
    # Each observed sharp instant must have a candidate. Penalize unused outputs.
    coverage = scores.amax(1)
    return -(coverage.mean()+.35*coverage.amin(1).mean()+.25*scores.amax(2).mean())


def train(steps=600):
    torch.manual_seed(1001)
    torch.set_num_threads(2)
    rng = np.random.default_rng(1001)
    data = [np.load(f'reg{i}.npy') for i in range(98)]
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        tiles = []
        for j in rng.integers(98, size=8):
            y, x = rng.integers(70, 330, size=2)
            tiles.append(data[j][:, y:y+48, x:x+48])
        batch = torch.tensor(np.stack(tiles), dtype=torch.float32)
        if step % 2:
            batch = batch.flip(-1)
        raw = batch[:, :1]
        x = (raw-F.avg_pool2d(raw, 13, 1, 6))/16.
        delta = 42.*torch.tanh(net(x))
        cost = loss(raw+delta, batch[:, 1:])+.00005*delta.square().mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
        if step == 450:
            opt.param_groups[0]['lr'] = .0005
        if step % 100 == 0 or step == steps-1:
            print(step, cost.item(), flush=True)
    probe = torch.randn(1, 1, 48, 48)
    np.savez('model.npz', probe=probe.numpy(), expected=net(probe).detach().numpy(),
             **{k: v.detach().numpy() for k, v in net.state_dict().items()})


if __name__ == '__main__':
    train()
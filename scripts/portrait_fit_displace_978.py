"""Jointly learn four temporal residuals and a smooth signed sampling field."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_patch_972 import load_samples
from portrait_fit_coherent_974 import loss
from portrait_fit_polyphase_976 import predict, crops


def network():
    layers = []
    for i, dilation in enumerate([1, 2, 3, 2, 1]):
        layers.append(torch.nn.Conv2d(4 if i == 0 else 24, 28 if i == 4 else 24,
                                      3, padding=dilation, dilation=dilation))
        if i < 4:
            layers.append(torch.nn.LeakyReLU(.15))
    return torch.nn.Sequential(*layers)


def displace(x, raw):
    n, _, h, w = x.shape
    value = x+32.*torch.tanh(raw[:, :5])
    field = F.avg_pool2d(raw[:, 5:], 9, 1, 4, count_include_pad=False)
    field = 6.*torch.tanh(F.avg_pool2d(field, 9, 1, 4, count_include_pad=False))
    y, z = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    origin = torch.stack([z, y], -1).to(raw)
    times = raw.new_tensor([-1., -1/3, 1/3, 1.]).reshape(1, 4, 1, 1, 1)
    grid = origin+times*field.permute(0, 2, 3, 1)[:, None]
    grid = 2.*grid/raw.new_tensor([w-1, h-1])-1.
    out = F.grid_sample(value[:, 1:].reshape(n*4, 1, h, w),
                        grid.reshape(n*4, h, w, 2), padding_mode='border',
                        align_corners=True)
    return torch.cat([value[:, :1], out.reshape(n, 4, h, w)], 1)


def train(data, steps=1000):
    torch.manual_seed(972)
    rng = np.random.default_rng(972)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for i in range(steps):
        batch = crops(data, rng, 2)
        batch = torch.tensor(batch, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        features = (x-F.avg_pool2d(x, 15, 1, 7))/16.
        y = displace(x, predict(net, features))
        # Match the local amount of variation without assigning a time direction.
        ref = batch[:, 1:, 12:-12, 12:-12]
        def spread(z):
            return (z.var(1, unbiased=False).mean((1, 2))+1.).log()
        amount = F.smooth_l1_loss(spread(y[:, 1:, 12:-12, 12:-12]), spread(ref))
        error = .075*amount+loss(y, batch[:, 1:])+.00005*(y-x).square().mean()
        opt.zero_grad()
        error.backward()
        opt.step()
        if i%100 == 0 or i == steps-1:
            print(i, float(error.detach()), flush=True)
        if i == steps*3//4:
            opt.param_groups[0]['lr'] = .0005
    return net


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = Path.cwd()
    model = train(load_samples(folder)).eval()
    probe = torch.randn(1, 1, 48, 48)
    with torch.no_grad():
        predicted = predict(model, probe).numpy()
    np.savez('model.npz', probe=probe.numpy(), predicted=predicted,
             **{k: v.detach().numpy() for k, v in model.state_dict().items()})
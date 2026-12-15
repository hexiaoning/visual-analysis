"""Offline training for portrait_joint_heads. All temporary data stays in memory."""
from pathlib import Path
import argparse
import json
import zipfile
import cv2
import numpy as np
import torch
import time
from torch import nn
import torch.nn.functional as F

class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.LeakyReLU(0.15))
        self.body = nn.ModuleList((nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.LeakyReLU(0.15), nn.Conv2d(32, 32, 3, padding=1)) for j in range(3)))
        self.last = nn.Conv2d(32, 64, 3, padding=1)

    def forward(self, x):
        v = self.entry(x)
        for layer in self.body:
            v = v + layer(v) * 0.25
        return self.last(v).reshape(-1, 4, 16, 32, 32)

def dataset(archive, dest):
    with zipfile.ZipFile(archive) as z:
        chosen = sorted((f for f in z.namelist() if f.endswith('.png')))
        np.random.default_rng(10625).shuffle(chosen)
        ids = chosen[:960]
        if len(chosen) < 1008:
            raise ValueError('Expected at least 1008 PNG files')
        split = dict(train=ids, test=chosen[960:1008], archive=str(archive))
        (dest / 'split.json').write_text(json.dumps(split), encoding='utf-8')
        out = []
        for f in ids:
            b = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), 1)
            g = cv2.cvtColor(cv2.resize(b, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            out.append(g)
    return torch.tensor(np.stack(out), dtype=torch.float32)[:, None]

def train(archive, dest):
    torch.set_num_threads(2)
    torch.manual_seed(625)
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    dest.mkdir(parents=True, exist_ok=False)
    high = dataset(archive, dest)
    print('data ready', flush=True)
    low = F.avg_pool2d(high, 4).round()
    base = F.interpolate(low, scale_factor=4, mode='bicubic', align_corners=False)
    tgt = F.pixel_unshuffle((high - base) / 24, 4)
    model = Net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    n = 2200
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0015, n, pct_start=0.08)
    t = time.perf_counter()
    for step in range(n):
        ids = torch.randint(len(low), (12,))
        x = (low[ids] - 127.0) / 56.0
        y = tgt[ids]
        if step % 2:
            x = torch.flip(x, [-1])
            y = F.pixel_unshuffle(torch.flip(F.pixel_shuffle(y, 4), [-1]), 4)
        pred = model(x)
        pred = pred - pred.mean(2, keepdim=True)
        res = pred - y[:, None]
        lossmap = (res ** 2 + 0.0025).sqrt().mean(2)
        # Reward both local alternatives and a coherent whole-face winner.
        local = F.avg_pool2d(lossmap, 6, 3)
        losses = lossmap[:, :, 9:25, 7:25].mean((-2, -1))
        p = min(1.0, step / 280.0)
        loss = (1 - 0.85 * p) * lossmap.mean() + 0.65 * p * local.min(1).values.mean() + 0.2 * p * losses.min(1).values.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == n - 1:
            print(step, round(time.perf_counter() - t, 1), float(loss.detach()), float(pred.detach().std(dim=1).mean()), flush=True)
            if step == n - 1:
                torch.onnx.export(model.eval(), torch.zeros(1, 1, 32, 32), str(dest / f'net-{step}.onnx'), opset_version=17)
                model.train()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.archive, args.output)

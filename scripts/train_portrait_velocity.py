"""Offline training only. Export a portable velocity network from aligned 512px faces."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = [24]+[40]*6+[16]
        for a, b in zip(channels, channels[1:]):
            layers.extend([nn.Conv2d(a, b, 3, padding=1), nn.SiLU()])
        self.net = nn.Sequential(*layers[:-1])

    def forward(self, x):
        a = self.net(x)
        return a-a.mean(1, keepdim=True)


def patches(x):
    """Sixteen luminance deviations and five conditioning planes per block."""
    g = F.avg_pool2d(x, 4).round()
    low = F.interpolate(g, scale_factor=4, mode='bicubic', align_corners=False)
    diff = F.pixel_unshuffle(x-low, 4)
    diff -= diff.mean(1, keepdim=True)
    h = F.pad(g, (1, 1, 1, 1), mode='replicate')
    con = [(g-128)/64]+[(h[:, :, i:i+32, j:j+32]-g)/40
                         for j, i in ((1, 0), (1, 2), (0, 1), (2, 1))]
    return torch.cat([diff/14., *con], 1).permute(0, 2, 3, 1).contiguous()


def load_faces(archive, manifest):
    names = sorted(manifest.get('train', manifest.get('names', [])))
    if (not names or len(names) != len(set(names)) or set(names) & set(manifest.get('test', []))):
        raise ValueError('Expected unique training filenames disjoint from test')
    images = []
    with zipfile.ZipFile(archive) as z:
        for key in names:
            picture = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), cv2.IMREAD_COLOR)
            if picture is None or picture.shape != (512, 512, 3):
                raise ValueError('Expected aligned 512px portrait: '+key)
            gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            images.append(cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA))
    return names, torch.from_numpy(np.stack(images)).float().unsqueeze(1)


def train(x, steps=5000):
    if steps < 32:
        raise ValueError('Need at least 32 steps for the warmup')
    torch.manual_seed(718)
    pairs = torch.cat([patches(x), patches(x.flip(3))])
    model = Velocity().to(memory_format=torch.channels_last)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, .002, steps, pct_start=.07)
    stats = []
    n = 12
    for i in range(steps):
        ix = torch.randint(len(pairs), (n, 1, 1))
        y = torch.randint(2, 17, (n, 1, 1))+torch.arange(16)[None, :, None]
        u = torch.randint(1, 16, (n, 1, 1))+torch.arange(16)[None, None, :]
        p = pairs[ix, y, u].permute(0, 3, 1, 2)
        clean = p[:, :16]
        noise = torch.randn_like(clean)
        noise -= noise.mean(1, keepdim=True)
        # Stratify time across the batch. Each step observes a different
        # rotation between training detail and mean-free Gaussian noise.
        theta = (torch.rand(n, 1, 1, 1)+torch.arange(n)[:, None, None, None])*(np.pi/2/n)
        a, b = theta.cos(), theta.sin()
        xt = clean*a+noise*b
        planes = [q*torch.ones_like(xt[:, :1]) for q in (2*a-1, 2*b-1, 2*a*b)]
        prediction = model(torch.cat([xt, p[:, 16:], *planes], 1))
        loss = F.mse_loss(prediction, noise*a-clean*b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        with torch.no_grad():
            for dst, src in zip(avg.parameters(), model.parameters()):
                dst.lerp_(src, max(.012, 2/(i+2)))
        if (i+1) % 250 == 0 or i in (0, 49, steps-1):
            stats.append([i+1, round(float(loss.detach()), 5)])
            print(stats[-1], flush=True)
    return avg, stats


def export(model, output):
    with torch.no_grad():
        torch.onnx.export(model, torch.zeros(1, 24, 32, 32), str(output), opset_version=17,
                          input_names=['state'], output_names=['velocity'],
                          dynamic_axes={'state': {0: 'batch'}, 'velocity': {0: 'batch'}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    torch.set_num_threads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    names, x = load_faces(args.archive, json.loads(args.split.read_text('utf-8-sig')))
    model, stats = train(x, args.steps)
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output/'velocity.onnx'
    export(model, target)
    log = dict(names=names, sha=hashlib.sha256(target.read_bytes()).hexdigest(), stats=stats)
    (args.output/'training.json').write_text(json.dumps(log, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()

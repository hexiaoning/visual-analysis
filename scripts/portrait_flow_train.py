"""Train a conditional flow on the nonconstant DCT coefficients of one face."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def data(archive, split):
    images = []
    with zipfile.ZipFile(archive) as z:
        for member in json.loads(split.read_text(encoding='utf8'))['train']:
            b = cv2.imdecode(np.frombuffer(z.read(member), np.uint8), 1)
            b = cv2.resize(b, (128, 128), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    return np.stack(images)


def basis():
    axis = np.arange(4, dtype=np.float64)
    d = np.cos((axis+.5)*axis[:, None]*np.pi/4.)/np.sqrt(2.)
    d[0] = .5
    return np.kron(d, d)[1:].astype(np.float32)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Conv2d(23, 48, 3, padding=1)
        self.body = nn.ModuleList(nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1)) for _ in range(4))
        self.last = nn.Conv2d(48, 15, 3, padding=1)

    def forward(self, inp):
        y = self.entry(inp)
        for layer in self.body:
            y = y+.25*layer(y)
        return self.last(y)


def pairs(images):
    # The missing residual is represented in the 15-dimensional subspace
    # orthogonal to each 4x4 block mean. Keep the mean as a condition only.
    high = torch.tensor(images, dtype=torch.float32)[:, None]
    tables = []
    for size in (32, 16):
        h = high if size == 32 else F.avg_pool2d(high, 2)
        h = torch.cat((h, h.flip(-1)))
        low = F.avg_pool2d(h, 4).round()
        base = F.interpolate(low, scale_factor=4, mode='bicubic', align_corners=False)
        coeff = F.conv2d(F.pixel_unshuffle(h-base, 4), torch.from_numpy(basis())[:, :, None, None])
        scale = coeff.std((0, 2, 3)).clamp(min=1.)
        cond = (low-127.)/56.
        hp = cond-F.avg_pool2d(cond, 3, 1, 1, count_include_pad=False)
        v = (torch.arange(size, dtype=torch.float32)+.5)*2/size-1.
        y, x = torch.meshgrid(v, v, indexing='ij')
        pos = torch.stack([x, y, torch.full_like(y, size/8.-3.)])[None].expand(len(h), -1, -1, -1)
        features = torch.cat([cond, hp*2., pos, coeff/scale[None, :, None, None]], dim=1)
        tables.append((features, scale))
    return tables


def train(images, output, steps=4800):
    torch.manual_seed(634)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    tables = pairs(images)
    net = Field().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, .0015, steps, pct_start=.08)
    start = time.perf_counter()
    n = 12
    for i in range(steps):
        samples, _ = tables[int(i % 4 == 3)]
        ix = torch.randint(len(samples), (n,))
        if samples.shape[-1] == 32:
            y, x = torch.randint(17, (2,)).tolist()
            samples = samples[:, :, y:y+16, x:x+16]
        cond, target = samples[ix].split((5, 15), 1)
        t = torch.rand(n, 1, 1, 1)
        noise = torch.randn_like(target)
        state = noise*(1.-t)+target*t
        clock = torch.cat((t*2.-1., (t*torch.pi).sin(), (t*torch.pi).cos()), 1)
        inp = torch.cat((state, cond, clock.expand(-1, -1, 16, 16)), 1)
        pred = net(inp.contiguous(memory_format=torch.channels_last))
        loss = F.mse_loss(pred, target-noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if i % 400 == 0 or i == steps-1:
            print(i, round(float(loss.detach()), 4), round(time.perf_counter()-start, 1), flush=True)
    probe = torch.randn(1, 23, 32, 32)
    torch.onnx.export(net.eval(), probe, str(output), opset_version=17, input_names=['features'],
                      dynamic_axes={'features': {0: 'batch', 2: 'height', 3: 'width'}})
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    ort_net = ort.InferenceSession(str(output), options, providers=['CPUExecutionProvider'])
    errors = []
    for size in (16, 32):
        x = torch.randn(4, 23, size, size)
        result = ort_net.run(None, {'features': x.numpy()})[0]
        error = float(np.max(np.abs(result-net(x).detach().numpy())))
        if not error < .001:
            raise ArithmeticError("Export mismatch")
        errors.append(error)
    info = dict(sha=hashlib.sha256(output.read_bytes()).hexdigest(), parity=errors,
                scale={str(size): spec[1].tolist() for size, spec in zip((32, 16), tables)})
    output.with_suffix('.json').write_text(json.dumps(info, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    train(data(args.archive, args.split), args.output)

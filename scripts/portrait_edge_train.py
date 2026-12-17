"""Train four correlated conditional detail directions from aligned blurred / clear pairs."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class EdgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(19, 32, 3, padding=1)
        self.layers = nn.ModuleList(nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                                  nn.Conv2d(32, 32, 3, padding=1)) for _ in range(3))
        self.finish = nn.Conv2d(32, 80, 1)

    def forward(self, gray):
        cells = F.pixel_unshuffle(gray, 4)
        low = cells.mean(1, keepdim=True)
        dx = F.pad(low[:, :, :, 2:]-low[:, :, :, :-2], (1, 1))
        dy = F.pad(low[:, :, 2:]-low[:, :, :-2], (0, 0, 1, 1))
        x = torch.cat(((cells-low)/22., (low-127.)/56., dx/42., dy/42.), 1)
        v = F.silu(self.start(x))
        for layer in self.layers:
            v = v+.25*layer(v)
        fields = self.finish(v).reshape(-1, 5, 16, 32, 32)
        return fields-fields.mean(2, keepdim=True)


def energy(residual, fields):
    """Gaussian likelihood with covariance I + U U^T, solving only a 4x4 system."""
    gram = fields@fields.transpose(-2, -1)
    k = torch.eye(4, device=fields.device)+gram
    proj = fields@residual.unsqueeze(-1)
    coefficients = torch.linalg.solve(k, proj)
    difference = residual-(fields.transpose(-2, -1)@coefficients).squeeze(-1)
    square = difference.square().sum(-1)+coefficients.square().sum((-2, -1))
    return (torch.linalg.slogdet(k).logabsdet+square).mean()/fields.shape[-1]


def objective(out, target):
    err = target-out[:, 0]
    v = out[:, 1:]
    # At 128px these four 16x16 windows cover the eyes, nose and lips.
    def parts(x):
        return torch.stack([x[..., j-2:j+2, i-2:i+2].flatten(-3)
                            for j, i in ((15, 12), (15, 20), (19, 16), (23, 16))], 1)

    r, u = parts(err), parts(v)
    jointly = energy(r.flatten(1), u.transpose(1, 2).flatten(2))
    separate = energy(r, u)
    # Directly optimize distance to the closest whole portrait, with paired signs.
    plus = (r.unsqueeze(2)-u).square().mean((1, 3))
    minus = (r.unsqueeze(2)+u).square().mean((1, 3))
    best = torch.minimum(plus, minus).min(1).values.mean()
    return .19*err.square().mean()+.11*r.square().mean()+.25*jointly+.20*separate+.25*best


def train(coarse, truth, output, steps=1600):
    if (coarse.shape != truth.shape or coarse.ndim != 3 or coarse.shape[1:] != (128, 128)
            or coarse.dtype != np.uint8 or truth.dtype != np.uint8 or len(coarse) < 128):
        raise ValueError("Expected aligned 128px grayscale pairs")
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(2661)
    torch.set_num_threads(2)
    guide = torch.tensor(coarse[:, None], dtype=torch.float32)
    target = torch.tensor(truth[:, None], dtype=torch.float32)-guide
    net = EdgeModel().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0016, steps, pct_start=.08)
    for step in range(steps):
        idx = torch.randint(len(guide), (10,))
        a, b = guide[idx], target[idx]
        if step % 2:
            a, b = a.flip(-1), b.flip(-1)
        y = F.pixel_unshuffle(b/18., 4)
        y = y-y.mean(1, keepdim=True)
        result = net(a)
        loss = objective(result, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step+1 == steps:
            print(step, float(loss.detach()), float(result[:, 1:].detach().std()), flush=True)
    sample = guide[:1].clone()
    net.eval()
    torch.onnx.export(net, sample, str(output), input_names=['guide'], output_names=['fields'],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(output), opt, providers=['CPUExecutionProvider'])
    observed = runtime.run(None, {'guide': sample.numpy()})[0]
    np.testing.assert_allclose(observed, net(sample).detach().numpy(), rtol=1.e-4, atol=2.e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path, help='NPZ with uint8 coarse and truth arrays, N by 128 by 128')
    parser.add_argument('output', type=Path, help='New ONNX file')
    args = parser.parse_args()
    with np.load(args.pairs, allow_pickle=False) as z:
        train(z['coarse'], z['truth'], args.output)


if __name__ == '__main__':
    main()

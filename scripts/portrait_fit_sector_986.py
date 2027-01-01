"""Train one shared estimate and four hypotheses indexed by exposure displacement."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from portrait_fit_coherent_974 import concordance
from portrait_fit_patch_972 import load_samples, network


def sector_weights(paths):
    """Assign frames to east, south, west, north relative to their centroid.

    Short displacements provide little directional evidence. Treat a stationary
    capture symmetrically, and give diagonals weight in both neighboring sectors.
    """
    paths = np.asarray(paths, float)
    if paths.ndim != 3 or paths.shape[1:] != (4, 2) or not np.isfinite(paths).all():
        raise ValueError("Expected four measured displacements per example")
    delta = paths-paths.mean(1, keepdims=True)
    xy = np.concatenate([delta, -delta], axis=2)
    logits = 5.*xy/np.sqrt((delta**2).sum(2, keepdims=True)+4.)
    prob = np.exp(logits-logits.max(2, keepdims=True))
    return (prob/prob.sum(2, keepdims=True)).transpose(0, 2, 1).astype('f')


def objective(output, truth, weights):
    if (output.ndim != 4 or output.shape[1:] != (5, 48, 48)
            or truth.shape != output[:, 1:].shape or weights.shape != (len(output), 4, 4)):
        raise ValueError("Expected a common head, four sectors and four observations")
    stack = torch.cat((output, truth), 1)
    score = 0.
    for size, scale in ((3, .35), (5, .40), (9, .25)):
        low = F.avg_pool2d(stack, size, 1, size//2)
        detail = (stack-low)[:, :, 10:-10, 10:-10].flatten(2)
        stack = low
        a, b = detail[:, :5], detail[:, 5:]
        score = score+scale*concordance(a, b)
    assigned = (weights*score[:, 1:]).sum(1)
    return 1.-.25*score[:, 0].mean()-.55*assigned.mean()-.20*score[:, 1:].amax(1).mean()


def train(data, paths, steps=1000):
    torch.manual_seed(986)
    rng = np.random.default_rng(986)
    weights = sector_weights(paths)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    for step in range(steps):
        coords = rng.integers([0, 160, 106], [len(data), 375, 365], (12, 3))
        tiles = np.stack([data[i, :, y:y+48, x:x+48] for i, y, x in coords])
        k = int(rng.integers(4))
        tiles = np.rot90(tiles, k, axes=(-2, -1)).copy()
        # A positive quarter turn maps right to up in image coordinates.
        target = torch.from_numpy(np.roll(weights[coords[:, 0]], -k, axis=1))
        batch = torch.tensor(tiles, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
        x = batch[:, :1]
        residual = 32.*torch.tanh(net((x-F.avg_pool2d(x, 15, 1, 7))/16.))
        loss = objective(x+residual, batch[:, 1:], target)+.00005*residual.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 3*steps//4:
            opt.param_groups[0]["lr"] = .0005
        if step % 100 == 0 or step == steps-1:
            print(step, loss.item(), flush=True)
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(2)
    paths = [json.loads(Path(f"teach{i}.json").read_text())["path"] for i in range(1, 99)]
    model = train(load_samples(Path.cwd()), paths)
    probe = torch.randn(1, 1, 48, 48)
    with torch.no_grad():
        np.savez("model.npz", probe=probe.numpy(), predicted=model(probe).numpy(),
                 **{k: v.detach().numpy() for k, v in model.state_dict().items()})
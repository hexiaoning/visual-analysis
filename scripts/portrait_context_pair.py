"""Fit local convolutional two-source proposals to independent training images."""
import cv2
import numpy as np

from portrait_ordered_inverse import _bands
from portrait_refitted_prior import _weak_direction, field_from_controls


def inputs(raw, kernel, condition=None):
    center, bands = _bands(raw, kernel)
    gray = center.mean(axis=2)
    high = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    norm = np.sqrt(6.25 + cv2.GaussianBlur(high * high, (0, 0), 2.4))[..., None]
    features = [center / 128. - 1., np.log(norm) - 2.]
    for j in (0, 1, 3, 5, 7):
        features.append(bands[j] / norm)
    if condition is not None:
        motion, detail, amount = condition
        k = np.float64(kernel) / np.sum(kernel, dtype=np.float64)
        if (motion.shape != raw.shape[:2]+(2,) or not np.isfinite(motion).all()
                or not np.isfinite([detail, amount]).all() or amount < 0):
            raise ValueError("Invalid motion condition")
        features.extend((motion, np.abs(motion), np.full_like(norm, detail), np.full_like(norm, amount)))
        for layer in (center, bands[3], bands[5]):
            features.append(_weak_direction(layer, k, motion, detail) * amount / norm)
    values = np.concatenate(features, axis=2).clip(-6., 6.).astype(np.float32)
    return center, norm, values


def example(photo, kernel, rng, *, conditional=False):
    k = np.float64(kernel) / np.sum(kernel, dtype=np.float64)
    src = np.float32(photo)
    motion = field_from_controls(rng.uniform(-1.8, 1.8, (4, 4, 2)), src.shape[:2])
    detail = rng.uniform(.18, .72)
    amount = np.float32(rng.choice([1., 1.35, 1.85, 2.5, 2.5, 2.5]))
    offset = _weak_direction(src, k, motion, detail)
    alt = np.rint(np.clip(src + amount * offset, 0., 255.))
    observed = cv2.filter2D(.5 * (src + alt), -1, k)
    raw = np.rint(observed).clip(0, 255).astype(np.uint8)
    condition = (motion, detail, amount) if conditional else None
    center, norm, values = inputs(raw, k, condition)
    targets = np.concatenate(((src-center)/norm, (alt-center)/norm), axis=-1)
    return np.concatenate((values, targets), axis=-1).astype(np.float32)


def fit(images, kernels, *, steps=1800, seed=374, conditional=False):
    import torch
    from torch import nn
    if (not len(images) or not len(kernels) or not isinstance(steps, int) or steps < 1
            or any(im.ndim != 3 or im.dtype != np.uint8 or im.shape[-1] != 3
                   or min(im.shape[:2]) < 32 for im in images)):
        raise ValueError("Expected RGB8 training photos, camera estimates and positive steps")
    for k in kernels:
        if (k.ndim != 2 or not k.size or not np.isfinite(k).all() or k.min() < 0
                or k.max() <= 0 or not all(n % 2 for n in k.shape)):
            raise ValueError("Invalid camera kernel")
    rng = np.random.default_rng(seed)
    patches = []
    for i, photo in enumerate(images):
        sample = example(photo, kernels[i % len(kernels)], rng, conditional=conditional)
        y, x = (rng.integers(n-31) for n in sample.shape[:2])
        patches.append(sample[y:y+32, x:x+32].copy())
    data = torch.from_numpy(np.stack(patches))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        layers = []
        for j in range(8):
            layers.append(nn.Conv2d(data.shape[-1]-6 if j == 0 else 24,
                                    6 if j == 7 else 24, 3, padding=1))
            if j < 7:
                layers.append(nn.LeakyReLU(.15))
        net = nn.Sequential(*layers).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        for step in range(steps):
            if step in (int(.70*steps), int(.90*steps)):
                opt.param_groups[0]['lr'] *= .3
            y, x = rng.integers(9, size=2)
            batch = data[torch.randint(len(data), (8,)), y:y+24, x:x+24].permute(0, 3, 1, 2)
            error = (net(batch[:, :-6]) - batch[:, -6:])[:, :, 3:-3, 3:-3]
            delta = error[:, 3:] - error[:, :3]
            loss = (.01+error.square()).sqrt().mean() + .35*(.01+delta.square()).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
                for m in net if isinstance(m, nn.Conv2d)]


def predict(raw, kernel, weights, condition=None):
    center, norm, state = inputs(raw, kernel, condition)
    if not weights:
        raise ValueError("Missing model weights")
    h, w = raw.shape[:2]
    for j, (filters, bias) in enumerate(weights):
        if (filters.shape != (len(bias), state.shape[-1], 3, 3) or bias.ndim != 1
                or not np.isfinite(filters).all() or not np.isfinite(bias).all()
                or (j + 1 == len(weights) and len(bias) != 6)):
            raise ValueError("Invalid convolution parameters")
        padded = np.pad(state, ((1, 1), (1, 1), (0, 0)), mode='reflect')
        view = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
        flat = view.reshape(h*w, -1)
        state = (flat @ filters.reshape(len(filters), -1).T + bias).reshape(h, w, -1)
        if j + 1 < len(weights):
            state = np.maximum(state, state*.15)
    return np.stack([center + norm * branch for branch in np.split(state, 2, axis=2)])

def trajectories(shape, digest):
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("Expected an input bitmap digest")
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    for i in range(24):
        if i < 16:
            angle = np.pi * (i % 8) / 4.
            vector = np.array([np.cos(angle), np.sin(angle)]) * (.85 if i < 8 else 1.65)
            controls = np.broadcast_to(vector, (4, 4, 2))
        else:
            controls = rng.uniform(-1.8, 1.8, (4, 4, 2))
        yield field_from_controls(controls, shape), .45, 2.5

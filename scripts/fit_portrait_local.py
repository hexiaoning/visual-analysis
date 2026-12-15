"""CPU research fit for a single blur's estimated PSFs. No model files are written."""
import numpy as np
from portrait_refitted_prior import simulated_pair, local_features, hypotheses, predict_pair
from portrait_local_axes import orientation_features, orientation_target, fit_axes, axis_field, mix_signed_pairs


def training_samples(photos, kernels, seed=3371, pixels=400):
    """Run on separate training photographs only. Keep samples grouped by photograph."""
    if not len(kernels) or not isinstance(pixels, int) or pixels < 1:
        raise ValueError("Missing PSFs or invalid pixel count")
    rng = np.random.default_rng(seed)
    for i, photo in enumerate(photos):
        k = kernels[i % len(kernels)]
        raw, alt, amount, motion, detail = simulated_pair(photo, k, rng, with_motion=True)
        axes = orientation_features(raw, k), orientation_target(motion)
        y, x = (rng.integers(0, n, pixels) for n in raw.shape[:2])
        center, scale, features = local_features(raw, k, y, x, hypothesis=(motion, detail, amount))
        delta = np.concatenate([v[y, x]-center for v in (photo, alt)], axis=1)
        yield np.concatenate((features, delta/scale), axis=1), axes


def fit_local(samples, steps=1800, seed=3371):
    """Fit signed outputs and the unsigned axis predictor on the same training split."""
    import torch
    from torch import nn

    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Training requires positive steps")
    data, axes = zip(*samples, strict=True)
    direction = fit_axes(axes)
    train = torch.from_numpy(np.concatenate(data))
    d = train.shape[1] - 6
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = nn.Sequential(nn.Linear(d, 80), nn.LeakyReLU(.15),
                            nn.Linear(80, 48), nn.LeakyReLU(.15), nn.Linear(48, 6))
        opt = torch.optim.AdamW(net.parameters(), lr=.0025)
        for step in range(steps):
            if step in (int(.65*steps), int(.9*steps)):
                opt.param_groups[0]['lr'] *= .35
            sample = train[torch.randint(0, len(train), (512,))]
            e = net(sample[:, :d]) - sample[:, d:]
            loss = (.01+e.square()).sqrt().mean() + .70*(.01+(e[:, 3:]-e[:, :3]).square()).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
               for m in net if isinstance(m, nn.Linear)]
    return weights, direction


def proposals(raw, kernel, digest, model, anchor, prior):
    """Yield both the directional and blended families before physical validation."""
    if (np.shape(anchor) != np.shape(raw) or np.shape(prior) != np.shape(raw)
            or not np.isfinite(anchor).all() or not np.isfinite(prior).all()):
        raise ValueError("Expected an inverse and a prior matching the input grid")
    weights, direction = model
    pairs = []
    for j, state in enumerate(hypotheses(digest, raw.shape[:2])):
        first, second = predict_pair(raw, kernel, weights, hypothesis=state)
        center = .5*(first+second)
        middle = .5*center + .25*anchor + .25*prior
        gap = .5*(second-first)
        if j < 8:
            pairs.append((middle, gap))
        for sign in (-1, 1):
            yield f'flow/{j}/{sign}', middle+sign*gap
    field = axis_field(orientation_features(raw, kernel), direction)
    yield from mix_signed_pairs(pairs, field)

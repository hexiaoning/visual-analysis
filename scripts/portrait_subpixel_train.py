"""Training only. Fit a stochastic subpixel prior on aligned grayscale portrait crops."""
import torch
from torch import nn
from torch.nn import functional as F


def tower(inputs, width, depth, outputs):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Conv2d(inputs, width, 3, padding=1), nn.LeakyReLU(.2)))
        inputs = width
    return nn.Sequential(*layers, nn.Conv2d(width, outputs, 3, padding=1))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = tower(8, 40, 6, 16)

    def forward(self, x):
        # Predict only the component the camera cannot observe.
        residual = self.net(x)
        return residual - residual.mean(1, keepdim=True)


def condition(x, noise, size):
    """Luminance, local curvature, position, pitch and three noise planes."""
    low = x[:, :1]
    fine = low - F.avg_pool2d(low, 3, 1, 1, count_include_pad=False)
    return torch.cat((low, 3.*fine, x[:, 1:], torch.full_like(low, size/8.-3.), noise), 1)


def differences(x):
    return torch.cat((x[..., 1:, 1:] - x[..., 1:, :-1],
                      x[..., 1:, 1:] - x[..., :-1, 1:]), 1)


def sample(faces, count, side, width):
    batch = faces[torch.randint(len(faces), (count,))].float().unsqueeze(1)
    if side == 16:
        batch = F.avg_pool2d(batch, 2)
    if torch.rand(()) < .5:
        batch = batch.flip(3)
    # Center the distribution on the aligned facial features, with context.
    start = (torch.rand(count, 2)*(side-width)*.8 +
             torch.tensor([.15, .10])*(side-width)).long()
    grid = torch.arange(width)[None, :] + start[:, :, None]
    y, x = grid[:, 0, :, None], grid[:, 1, None, :]
    target = F.pixel_unshuffle(batch, 4)[torch.arange(count)[:, None, None], :, y, x]
    target = target.permute(0, 3, 1, 2).contiguous()
    low = target.mean(1, keepdim=True).round()
    yy, xx = torch.broadcast_tensors(y, x)
    coords = (torch.stack((xx, yy), 1).float()+.5)*(2./side)-1.
    low = (low-127.)/56.
    target = F.pixel_shuffle((target-127.)/24., 4)
    base = F.interpolate(low*(56./24.), scale_factor=4, mode='bicubic', align_corners=False)
    noise = torch.randn(count, 3, width, width)
    obs = torch.cat((low, coords), 1)
    inputs = torch.cat([condition(obs, z, side) for z in (noise, -noise)])
    return inputs, base, target


def train(faces, steps, seed, report):
    if faces.ndim != 3 or faces.shape[1:] != (128, 128) or faces.dtype != torch.uint8 or len(faces) < 16:
        raise ValueError("Expected aligned 128px training samples")
    torch.manual_seed(seed)
    gen = Generator()
    critic = tower(16, 32, 4, 1)
    opt = torch.optim.Adam(gen.parameters(), lr=.001, betas=(.9, .99))
    judge = torch.optim.Adam(critic.parameters(), lr=.0003, betas=(.5, .99))

    def score(pic):
        # Show the critic inter-pixel structure, omitting the crop boundary.
        high = pic - F.avg_pool2d(pic, 5, 1, 2)
        return critic(F.pixel_unshuffle(high, 4)[:, :, 1:-1, 1:-1])[:, :, 2:-2, 2:-2]

    for step in range(steps):
        if step in (steps*2//3, steps*9//10):
            opt.param_groups[0]['lr'] *= .5
        inputs, base, target = sample(faces, 8, 16 if step % 4 == 0 else 32, 12)
        fake = base.repeat(2, 1, 1, 1) + F.pixel_shuffle(gen(inputs), 4)
        real = target.repeat(2, 1, 1, 1)
        adversarial = step >= steps//5
        if adversarial:
            critic.requires_grad_(True)
            judge.zero_grad(set_to_none=True)
            loss_d = F.relu(1.-score(target)).mean()+F.relu(1.+score(fake.detach())).mean()
            loss_d.backward()
            judge.step()
            critic.requires_grad_(False)
        opt.zero_grad(set_to_none=True)
        error = (fake-real).abs()+.7*F.pad((differences(fake)-differences(real)).abs().mean(1, keepdim=True),
                                            (1, 0, 1, 0))
        # The same draw must explain an entire 4x4 group of low-res cells.
        local = F.avg_pool2d(error, 16).reshape(2, -1)
        fidelity = .8*local.amin(0).mean()+.2*local.mean()
        loss = fidelity
        if adversarial:
            loss = loss - .032*score(fake).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(gen.parameters(), 1.)
        opt.step()
        if step % 250 == 0 or step == steps-1:
            a, b = fake.detach().chunk(2)
            report(step, float(fidelity.detach()), float((a-b).abs().mean()))
    return gen.eval()

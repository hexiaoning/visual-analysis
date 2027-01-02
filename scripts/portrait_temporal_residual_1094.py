"""Fit an exposure trajectory with one unknown direction per crop."""
import torch
from portrait_local_spectrum_1088 import LocalSpectrum, smooth, agreement


class TemporalResidual(LocalSpectrum):
    """Shared deblur plus odd drift, even curvature and an inner-frame correction."""
    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("expected one grayscale exposure")
        low = smooth(x, 7)
        h = self.stem(torch.cat([x/4, x-low, 3*(x-smooth(x, 3))], dim=1))
        for layer in self.blocks:
            h = h+layer(h)
        base, drift, bend, inner = self.head(h).chunk(4, 1)
        outer = base+bend
        middle = base-bend
        offset = drift/3+inner
        z = torch.cat([outer-drift, middle-offset, middle+offset, outer+drift], 1)
        return x+1.5*torch.tanh(z)


def trajectory_loss(pred, truth):
    """Compare entire sequences, allowing time reversal but no local reordering."""
    if pred.shape != truth.shape or pred.ndim != 4 or pred.size(1) != 4 or min(pred.shape[-2:]) < 20:
        raise ValueError("expected four time-ordered luminance planes")

    def bands(z):
        a, b = smooth(z, 3), smooth(z, 7)
        return z-a, a-b, b

    scores = sum(w*agreement(a, b) for a, b, w in
                 zip(bands(pred), bands(truth), (.35, .4, .25)))
    # Give the motion term one sign for every spatial position and time interval.
    def velocity(z):
        return smooth(z.diff(dim=1), 5)[..., 6:-6, 6:-6]

    p, q = velocity(pred), velocity(truth)
    costs = []
    for s, v in ((scores, q), (scores.flip(2), -q.flip(1))):
        error = (p-v).abs().mean((1, 2, 3))
        costs.append(1-s.diagonal(dim1=1, dim2=2).mean(1)+.55*error)
    mean_error = (pred.mean(1)-truth.mean(1)).abs().mean()
    return torch.stack(costs).min(0).values.mean()+.15*mean_error
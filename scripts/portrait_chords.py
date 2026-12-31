"""Predict two unsigned directions of change around a registered exposure."""
from portrait_burst_luma import Burst, torch, F


class Chords(Burst):
    def forward(self, x):
        y = super().forward(x)
        center = y[:, :1]
        a, b = (y[:, 1:3]-y[:, 3:5]).chunk(2, 1)
        return torch.cat((center, center+a, center-a, center+b, center-b), 1)


def chord_loss(output, targets):
    if output.ndim != 4 or output.shape[1] != 5 or targets.shape != output[:, 1:].shape:
        raise ValueError("Expected a center plus two pairs and four reference frames")
    if min(output.shape[2:]) < 24:
        raise ValueError("Training crops must be at least 24 pixels across")
    p, t = (x[..., 8:-8, 8:-8]/16 for x in (output, targets))
    mid = t.mean(1, keepdim=True)
    center = p[:, :1]

    def cost(v):
        def norm(x):
            return (x.square()+.0025).sqrt().mean((2, 3))
        return norm(v)+norm(v.diff(dim=2))+norm(v.diff(dim=3))

    # Compare the two end frames and the two interior frames, allowing
    # independent changes of sign but no per-pixel swaps within a crop.
    chord = torch.stack((p[:, 1]-p[:, 2], p[:, 3]-p[:, 4]), 1)
    ref = torch.stack((t[:, 0]-t[:, 3], t[:, 1]-t[:, 2]), 1)
    signed = torch.minimum(cost(chord-ref), cost(chord+ref))
    amplitude = cost(chord.abs()-ref.abs())
    edges = sum(F.l1_loss(F.avg_pool2d(center.diff(dim=d).abs(), 4),
                          F.avg_pool2d(t.diff(dim=d).abs().mean(1, keepdim=True), 4))
                for d in (2, 3))
    return cost(center-mid).mean()+2*edges+.5*signed.mean()+.6*amplitude.mean()

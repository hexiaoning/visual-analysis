"""Supervise complementary facial ridge appearances with local temporal ranks."""
import torch
from portrait_local_spectrum_1088 import LocalSpectrum, smooth, agreement


def ridge_targets(frames):
    """Give each pixel four targets ordered by neighborhood dark-line response.

    Use local averages of the ordering weights, so boundaries between two
    rankings blend rather than abruptly switching reference frames.
    """
    if frames.ndim != 4 or frames.shape[1] != 4 or min(frames.shape[2:]) < 32:
        raise ValueError("four time samples required")
    fine = smooth(frames, 3)
    base = smooth(smooth(frames, 11), 11)
    dark = (base-fine).clamp_min(0.)
    response = smooth(dark, 9)+.35*smooth(dark, 3)
    # Tied frames share their rank mass even if their texture differs.
    order = response.sort(1).values
    diff = (order[:, :, None]-response[:, None]).abs()
    weights = torch.softmax(-diff/.008, dim=2)
    weights = smooth(weights.flatten(1, 2), 5).reshape_as(weights)
    return (weights*frames[:, None]).sum(2)


def ridge_loss(pred, truth):
    if pred.shape != truth.shape:
        raise ValueError("mismatched prediction and reference")
    target = ridge_targets(truth)
    def bands(z):
        fine = smooth(z, 3)
        middle = smooth(z, 7)
        return z-fine, fine-middle, middle
    score = sum(w*agreement(p, t).diagonal(dim1=1, dim2=2).mean()
                for w, p, t in zip((.28, .37, .35), bands(pred), bands(target)))
    def range_map(z):
        return smooth(z[:, -1:]-z[:, :1], 3)
    spread = (range_map(pred)-range_map(target)).abs().mean()
    bias = (pred.mean(1)-truth.mean(1)).abs().mean()
    return 1-score+.32*spread+.2*bias+.25*(pred-target).abs().mean()
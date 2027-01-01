"""Train exposure hypotheses against registration uncertainty."""
import torch
from torch.nn import functional as F
from portrait_band_loss import _metric, _ORDERS


def robust_set_loss(pred, truth):
    """Match complete hypotheses and minimize their worst shifted edge loss."""
    if (pred.ndim != 4 or pred.shape[1] != 5 or pred[:, 1:].shape != truth.shape
            or min(pred.shape[-2:]) < 40):
        raise ValueError("Expected five estimates and four aligned exposures")
    x = torch.cat((pred, truth), 1)
    distance = 0.
    for size in (3, 7, 13):
        low = F.avg_pool2d(x, size, 1, size//2)
        band = (x-low)[..., 6:-6, 6:-6]
        distance = distance + _metric(band[:, :5], band[:, 5:])
        if size == 7:
            # Compare both signed directions under the same shift.
            dx = low[..., 2:-2, 4:]-low[..., 2:-2, :-4]
            dy = low[..., 4:, 2:-2]-low[..., :-4, 2:-2]
            def worst_shift_cost(g):
                shifted = torch.cat([torch.roll(g[:, 5:], (i, j), (2, 3))
                                     for i in (-2, 0, 2) for j in (-2, 0, 2)], 1)
                return _metric(g[:, :5], shifted).reshape(len(x), 5, 9, 4)
            penalty = .5*(worst_shift_cost(dx)+worst_shift_cost(dy))
            distance = distance + 2.*penalty.amax(2)
        x = low
    orders = torch.tensor(_ORDERS, device=x.device)
    costs = distance[:, 1:][:, torch.arange(4, device=x.device), orders]
    joint = (.6*costs.mean(2)+.4*costs.amax(2)).amin(1)
    dc = (pred-truth.mean(1, keepdim=True))[..., 12:-12, 12:-12].abs().mean()
    return joint.mean()+.35*distance[:, 0].mean()+dc/48.

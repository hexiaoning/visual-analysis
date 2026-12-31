"""Train a bank to distinguish paired appearances under shared pose uncertainty."""
import numpy as np


def pair_scores(scores, *, target=.025, weight=.5):
    """Select one ordered candidate pair per pair of distinct frame indices.

    Each frame must prefer its assigned proposal for every registration.
    The weaker of the two preferences is capped to avoid rewarding caricatures.
    Return mean utility, a subgradient, and mean uncapped winning preference.
    """
    if (scores.ndim != 4 or scores.shape[1:3] != (4, 9) or not len(scores)
            or scores.shape[-1] < 2 or not np.isfinite(scores).all()
            or not np.isfinite([weight, target]).all() or weight < 0 or target <= 0):
        raise ValueError("Expected finite scores [batch,4,9,at least 2] and valid margin")
    batch, _, _, count = scores.shape
    u, v = np.triu_indices(4, 1)
    diff = scores[..., :, None] - scores[..., None, :]
    lower = diff.min(axis=2)
    worst = scores.min(axis=2)
    advantage = np.minimum(lower[:, u], lower[:, v].swapaxes(-1, -2))
    utility = .5*(worst[:, u, :, None] + worst[:, v, None, :])
    utility += weight*np.minimum(target, advantage)
    diagonal = np.arange(count)
    utility[:, :, diagonal, diagonal] = -np.inf
    best = utility.reshape(batch, 6, -1).argmax(axis=-1)
    p, q = np.divmod(best, count)
    b = np.arange(batch)[:, None]
    pair = np.arange(6)
    grad = np.zeros_like(scores, dtype=np.float64)
    for frame, choice in [(u, p), (v, q)]:
        shift = scores[b, frame, :, choice].argmin(-1)
        np.add.at(grad, (b, frame, shift, choice), .5)

    weak = lower[b, u, p, q] <= lower[b, v, q, p]
    i = np.where(weak, u, v)
    own, other = np.where(weak, p, q), np.where(weak, q, p)
    registration = diff[b, i, :, own, other].argmin(-1)
    margin = advantage[b, pair, p, q]
    multiplier = weight*(margin < target)
    np.add.at(grad, (b, i, registration, own), multiplier)
    np.add.at(grad, (b, i, registration, other), -multiplier)
    return utility[b, pair, p, q].mean(), grad/(batch*6), margin.mean()


def objective(weights, gram, cross, weight=.5):
    """Differentiate the region-normalized gradient scores of the local filters."""
    ax = gram @ weights
    norm = np.sqrt(np.maximum(0., np.sum(weights*ax, axis=2)) + 1.e-8)
    targets = cross.reshape(*gram.shape[:2], 36, 25)
    score = (targets @ weights) / norm[:, :, None, :]
    pooled = score.mean(1).reshape(len(gram), 4, 9, -1)
    value, derivative, margin = pair_scores(pooled, weight=weight)
    d = derivative.reshape(len(gram), 1, 36, -1)
    a = targets.swapaxes(2, 3) @ d
    b = (d*score).sum(axis=2)
    grad = (a/norm[:, :, None, :] - ax*(b/norm**2)[:, :, None, :]).sum(0)/4
    return value, grad, margin

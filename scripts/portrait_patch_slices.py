"""Predict four unordered residual patches from one aligned luma plane."""
import numpy as np
from itertools import permutations

ORDERS = np.array(list(permutations(range(4))))


def basis():
    """Low and intermediate spatial frequencies of a 12x12 patch."""
    t = np.arange(12)+.5
    waves = np.cos(np.pi*np.outer(np.arange(8), t)/12)
    waves /= np.linalg.norm(waves, axis=1, keepdims=True)
    return np.stack([np.outer(waves[y], waves[x]).ravel()
                     for y in range(8) for x in range(8) if x+y <= 7]).astype('f')


def patches(gray, frames=None):
    if gray.shape != (192, 192) or not np.isfinite(gray).all():
        raise ValueError("Expected 192px observation")
    def windows(a, size):
        pad = size//2-3
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(a, pad, mode='reflect'), (size, size))[::6, ::6]

    block = windows(gray, 18).reshape(1024, 18, 18)
    center = block[:, 3:15, 3:15].reshape(-1, 144)
    mean = center.mean(axis=1, keepdims=True)
    scale = np.sqrt(center.var(1, keepdims=True)+36.)
    small = block.reshape(-1, 9, 2, 9, 2).mean((2, 4)).reshape(-1, 81)
    code = basis()
    features = np.concatenate([(small-mean)/scale, (center-mean) @ code.T/(4*scale)], axis=1)
    if frames is None:
        return features, scale
    if frames.shape != (4, 192, 192) or not np.isfinite(frames).all():
        raise ValueError("Expected four finite targets")
    labels = np.stack([(windows(frame, 12).reshape(-1, 144)-center) @ code.T/scale
                       for frame in frames], axis=1)
    return features, labels


def sliced_loss(prediction, labels, directions):
    """Sort projected responses, preserving no fixed order across targets."""
    if (prediction.shape != labels.shape or prediction.ndim != 3
            or prediction.shape[1] != 4 or directions.ndim != 2
            or prediction.shape[2] != directions.shape[0] or not directions.size):
        raise ValueError("Invalid prediction, label or projection shape")
    projected = prediction @ directions
    order = np.argsort(projected, axis=1)
    diff = np.take_along_axis(projected, order, axis=1)-np.sort(labels @ directions, axis=1)
    robust = np.sqrt(diff*diff+.01)
    grad = np.empty_like(diff)
    np.put_along_axis(grad, order, diff/robust, axis=1)
    return robust.mean(), (grad @ directions.T)/diff.size


def predict(gray, parameters):
    x, scale = patches(gray)
    for i in range(0, len(parameters), 2):
        x = x @ parameters[i] + parameters[i+1]
        if i+2 < len(parameters):
            x = np.maximum(x, 0)
    residual = (x.reshape(-1, 4, 36)*scale[:, None]) @ basis()
    return residual.reshape(32, 32, 4, 12, 12)

def synchronize(blocks, passes=8):
    """Reorder local modes by overlap agreement, conserving all four at each site."""
    if blocks.shape != (32, 32, 4, 12, 12) or not np.isfinite(blocks).all():
        raise ValueError("Expected finite 32x32 grid of four patches")
    def agreement(left, right):
        x, y = [a.reshape(*a.shape[:3], -1).astype('d') for a in (left, right)]
        x -= x.mean(axis=2, keepdims=True)
        y -= y.mean(axis=2, keepdims=True)
        return x @ y.swapaxes(-1, -2)

    across = agreement(blocks[:, :-1, :, :, 6:], blocks[:, 1:, :, :, :6])
    down = agreement(blocks[:-1, :, :, 6:, :], blocks[1:, :, :, :6, :])
    index = np.broadcast_to(np.arange(4), blocks.shape[:3]).copy()
    checker = np.indices(index.shape[:2]).sum(0) % 2
    def given(pair, neighbor):
        return np.take_along_axis(pair, neighbor[:, :, None, :], axis=3)
    def weights():
        cost = np.zeros((*index.shape, 4))
        cost[:, :-1] += given(across, index[:, 1:])
        cost[:, 1:] += given(across.swapaxes(-1, -2), index[:, :-1])
        cost[:-1] += given(down, index[1:])
        cost[1:] += given(down.swapaxes(-1, -2), index[:-1])
        return cost
    choices = np.eye(4)[ORDERS].transpose(0, 2, 1).reshape(24, 16)
    def total():
        return float(np.take_along_axis(weights(), index[:, :, None, :], axis=2).sum()/2)
    trace = [total()]
    for _ in range(passes):
        changes = 0
        for color in (0, 1):
            selected = checker == color
            cost = weights()[selected]
            values = cost.reshape(-1, 16) @ choices.T
            old = index[selected]
            current = np.take_along_axis(cost, old[:, None, :], axis=1).sum((1, 2))
            better = values.max(1) > current+1.e-7
            changes += int(better.sum())
            old[better] = ORDERS[values.argmax(1)[better]]
            index[selected] = old
        trace.append(total())
        if not changes:
            break
    return np.take_along_axis(blocks, index[..., None, None], axis=2), trace


def assemble(blocks):
    """Raised-cosine overlap-add, cropped back to the unpadded extent."""
    if blocks.shape != (32, 32, 4, 12, 12) or not np.isfinite(blocks).all():
        raise ValueError("Expected four 12px patches per grid point")
    w = np.sin(np.pi*(np.arange(12)+.5)/12)**2
    weights = np.outer(w, w)
    result = np.zeros((4, 198, 198), dtype='f')
    area = np.zeros((198, 198), dtype='f')
    for y in range(12):
        for x in range(12):
            view = np.s_[y:y+192:6, x:x+192:6]
            result[:, view[0], view[1]] += weights[y, x]*blocks[..., y, x].transpose(2, 0, 1)
            area[view] += weights[y, x]
    return (result/area)[:, 3:-3, 3:-3]

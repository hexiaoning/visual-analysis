"""Combine quarter-turn predictions in the original image coordinate system."""
import numpy as np

from portrait_branches import measured_features
from portrait_contour_969 import screen_route
from portrait_guided_phase import edge_strength
from portrait_patch_972 import features, render, select
from portrait_retain_anchor import distinct_views


def undo_rotation(logits, turns):
    if (logits.ndim != 3 or logits.shape[0] != 5 or not np.isfinite(logits).all()
            or turns not in range(4)):
        raise ValueError("Expected five finite maps and a quarter-turn count")
    ordered = np.rot90(logits, -turns, axes=(1, 2)).copy()
    ordered[1:] = np.roll(ordered[1:], turns, axis=0)
    return ordered


def predict(source, model):
    x = features(source)
    estimates = []
    for turns in range(4):
        rotated = np.ascontiguousarray(np.rot90(x, turns, axes=(-2, -1)))
        estimates.append(undo_rotation(model([rotated])[0][0], turns))
    return render(source, np.mean(estimates, axis=0))


def candidates(source, model):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(guarded=True, periodic=energy, ids=[1])
    outputs = predict(source, model)
    pics = np.stack([source, *outputs])
    desc = measured_features(pics, np.ones((512, 512), 'f'))
    meta = dict(guarded=False, edge=[float(edge_strength(p)) for p in pics],
                fit=(desc@desc[0]).tolist(),
                rms=float(np.sqrt(np.mean((outputs.mean(0)-source)**2))))
    meta["ids"] = select(meta, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, meta


def contour_pair(center, first, second, *, wide=False):
    """Keep shared sharp detail and amplify smooth signed displacement only."""
    import cv2
    for pic in (center, first, second):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected aligned BGR images")
    half = (first.astype('f')-second.astype('f')).mean(axis=2)*.5
    low = cv2.GaussianBlur(half, (0, 0), 1.6)
    gain, limit = (7., 32.) if wide else (3., 22.)
    shift = limit*np.tanh((half+gain*low)/limit)
    return np.stack([np.rint(center+s*shift[..., None]).clip(0, 255).astype('uint8')
                     for s in (1., -1.)])


def contour_selection(bank, *, wide=False):
    """Compare both members directly before replacing a common prediction."""
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected input, common estimate and four sector images")
    horizontal = contour_pair(bank[1], bank[2], bank[4], wide=wide)
    vertical = contour_pair(bank[1], bank[3], bank[5], wide=wide)
    pics = np.stack([bank[0], bank[1], *horizontal, *vertical])
    g = measured_features(pics, np.ones((512, 512), 'f'))
    fit = g@g[0]
    edge = [float(edge_strength(p)) for p in pics]
    diff = distinct_views(pics, pics[0])
    eligible = []
    for a, b in ((2, 3), (4, 5)):
        if (min(fit[a], fit[b]) >= .55 and diff(a, b)
                and all(.90*edge[1] <= edge[j] <= 2.*edge[1] for j in (a, b))):
            eligible.append([a, b])
    ids = max(eligible, key=lambda pair: min(fit[j] for j in pair), default=[1])
    return pics, dict(ids=ids, fit=fit.tolist(), edge=edge, rms=float(
        np.sqrt(np.mean((pics[1].astype('f')-pics[0])**2))))
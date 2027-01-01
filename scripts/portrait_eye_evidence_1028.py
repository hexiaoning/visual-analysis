"""Restrict eyelid synthesis to observations supporting bilateral closure."""
import numpy as np

from portrait_curve_replay_1027 import choose, propose
from portrait_opening import measure
from portrait_shape_statistics import locate


def supports_blink(opening):
    if opening is None:
        return False
    a = np.asarray(opening, dtype=float)
    if a.shape != (2, 3) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected valid two-scale eye and mouth openings")
    eyes = a[:, :2]
    return bool(eyes.max() < 7 and eyes.mean(axis=1).max() <= 5.5)


def select(raw, pics, opening, detect):
    """Filter before competition, so a rejected blink cannot suppress a valid face."""
    strong = supports_blink(opening)
    if strong or len(pics) <= 2:
        return choose(raw, pics, detect)
    if opening is not None and np.mean(np.asarray(opening)[:, :2]) < 7:
        trial = choose(raw, pics, detect)
        eye = trial['eye']
        if any(i >= 2 and eye[i] > max(eye[:2]) for i in trial['ids']):
            trial['ids'] = [i for i in trial['ids'] if i < 2 or eye[i] > max(eye[:2])]
            return trial
    return choose(raw, pics[:2], detect)


def infer(raw, prior_fn, landmark_fn, detect):
    opening = measure(raw, landmark_fn)
    prior = prior_fn(raw)
    pics = propose(raw, prior, locate(prior, landmark_fn))
    return pics, select(raw, pics, opening, detect)
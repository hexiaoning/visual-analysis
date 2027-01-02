"""Frozen single-image composition of the 1078 continuous transition trial."""
import numpy as np

from portrait_band_reliability_1075 import render
from portrait_exposure_replay_1038 import choose
from portrait_proximal_1074 import generate as project
from portrait_relative_motion_1069 import generate as motion
from portrait_supported_crop import supported_crop
from portrait_transition_1078 import continuous


def hypotheses(frame, affine, model, decode):
    """Use the original frame for motion and only its aligned crop for priors."""
    raw, valid = supported_crop(frame, affine)
    priors = [decode(name, raw) for name in ("pcflow", "gfpgan")]
    generated, _ = project(raw, valid, priors)
    calibrated = np.stack([render(raw, generated[j], model, f, conserve=True)
                           for j in (2, 6) for f in (.75, .5, 0.)])
    local, _ = motion(frame, affine)
    endpoints = [continuous(local[j], valid) for j in (3, 4, 6, 7)]
    return raw, np.concatenate([calibrated]+endpoints)


def subset(screening, indices):
    """Apply the same selection rule to a predeclared subset without references."""
    rows = screening["rows"]
    allowed = set(indices)
    if not allowed or not allowed.issubset(range(len(rows))):
        raise ValueError("invalid subset")
    values = [r["eye"]+r["train"] if i in allowed and r["clear"] and
              r["detector"] >= .32 and min(r["eye"], r["train"]) >= .55 else None
              for i, r in enumerate(rows)]
    return choose(values, screening["links"])
"""Reuse a portrait proposal at another plausible exposure."""

from fractions import Fraction
from numbers import Rational

import numpy as np


def transfer_exposure(camera, observation, proposal, source_gain):
    """Preserve the model's predicted capture colors before enforcing exact replay."""
    source = np.asarray(proposal)
    if source.dtype != np.uint8 or not isinstance(source_gain, Rational) or source_gain <= 0:
        raise ValueError("Expected an RGB8 proposal and a positive rational source gain")
    if camera.gain <= 0 or camera.offset != 0:
        raise ValueError("Exposure transfer requires a positive destination gain and zero offset")
    ratio = Fraction(source_gain) / camera.gain
    palette = np.array([min(255, round(value * ratio)) for value in range(256)], dtype=np.uint8)
    return camera.project_smooth(observation, palette[source])

"""Factor four-corner motion estimates into independent local focus hypotheses."""

from itertools import product

import numpy as np


def focus_hypotheses(fitted, step=5.):
    """Cross every low/high focus assignment with single-corner angle changes.

    Each input fit shares a width across the frame. For each of the two
    extreme widths, the center is computed in length and doubled-angle space
    to respect the 180-degree period of a motion kernel.
    """
    profiles = np.asarray(fitted, dtype=np.float64)
    if (profiles.ndim != 3 or profiles.shape[1:] != (4, 3) or len(profiles) < 2
            or not np.isfinite(profiles).all() or np.any(profiles[:, :, (0, 2)] <= 0)
            or not np.isfinite(step) or not 0. < step < 90.):
        raise ValueError("Expected positive finite motion parameters and angular step")
    widths = profiles[:, :, 2]
    if np.any(widths != widths[:, :1]) or widths.min() == widths.max():
        raise ValueError("Expected at least two different frame-wide widths")
    centers = []
    for width in (widths.min(), widths.max()):
        subset = profiles[widths[:, 0] == width]
        phase = np.mean(np.exp(2j * np.deg2rad(subset[:, :, 1])), axis=0)
        if np.any(np.abs(phase) < 1.e-8):
            raise ValueError("The axial mean angle is ambiguous")
        center = subset.mean(axis=0)
        center[:, 1] = .5 * np.rad2deg(np.angle(phase))
        centers.append(center)
    for selection in product((0, 1), repeat=4):
        base = np.stack([centers[level][j] for j, level in enumerate(selection)])
        yield base.copy()
        for corner in range(4):
            for sign in (-1, 1):
                proposal = base.copy()
                proposal[corner, 1] += sign * step
                yield proposal

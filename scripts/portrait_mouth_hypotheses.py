"""Keep several mouth shapes when selecting compatible donor photographs."""

import numpy as np

from portrait_part_transplant import part_similarity


def mouth_expression(points):
    """Measure lip aperture and the signed offset from the mouth-corner axis."""
    marks = np.asarray(points, dtype=np.float64)
    if marks.ndim < 2 or marks.shape[-2:] != (98, 2) or not np.isfinite(marks).all():
        raise ValueError("Expected finite 98-point portrait landmarks")
    left, right = marks[..., 76, :], marks[..., 82, :]
    axis = right - left
    span = np.linalg.norm(axis, axis=-1)
    if np.any(span <= 1.e-6):
        raise ValueError("Mouth corners must have distinct positions")
    vertical = np.stack((-axis[..., 1], axis[..., 0]), axis=-1)
    vertical /= span[..., None]
    middle = .5 * (left + right)
    position = ((marks[..., 76:96, :] - middle[..., None, :]) * vertical[..., None, :]).sum(axis=-1)
    aperture = np.ptp(position[..., 12:], axis=-1) / span
    curvature = position[..., :12].mean(axis=-1) / span
    return np.stack((aperture, curvature), axis=-1)


def mouth_donor_frame(source, target):
    """Fit roll and scale from the eyes, then translate the donor's mouth center."""
    def frame(points):
        marks = np.asarray(points, dtype=np.float64)
        if marks.shape != (98, 2) or not np.isfinite(marks).all():
            raise ValueError("Expected finite 98-point portrait landmarks")
        lateral = marks[68:76].mean(axis=0) - marks[60:68].mean(axis=0)
        center = marks[76:88].mean(axis=0)
        return np.stack((center - .5 * lateral, center + .5 * lateral))
    return part_similarity(frame(source), frame(target))


def expression_shortlist(costs, expressions):
    """Return equal-size ordinary and expression-stratified donor shortlists."""
    score = np.asarray(costs, dtype=np.float64)
    profiles = np.asarray(expressions, dtype=np.float64)
    if (score.ndim != 1 or profiles.shape != (len(score), 2) or len(score) < 6
            or not np.isfinite(score).all() or not np.isfinite(profiles).all()):
        raise ValueError("Expected six or more scored finite mouth profiles")
    aperture_bins = np.quantile(profiles[:, 0], (1/3, 2/3))
    curvature_split = np.median(profiles[:, 1])
    strata = 2 * np.searchsorted(aperture_bins, profiles[:, 0], side="right")
    strata += profiles[:, 1] >= curvature_split
    order = np.argsort(score, kind="stable")
    diversified = {}
    for index in order:
        diversified.setdefault(int(strata[index]), int(index))
    selected = list(diversified.values())
    for index in order:
        if len(selected) == 6:
            break
        if index not in selected:
            selected.append(int(index))
    return order[:6], np.asarray(selected), strata

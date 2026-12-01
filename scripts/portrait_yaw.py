"""Generate source-preserving portrait pose hypotheses from 3D landmarks."""

import numpy as np


def yaw_offsets(vertices, degrees, center):
    """Return the change of projected camera-plane coordinates after a yaw.

    vertices and center use a common orthographic camera coordinate system.
    The depth axis is positive toward the camera and the vertical axis stays
    fixed. Changes to the horizontal coordinate depend on each point's depth.
    """
    cloud = np.asarray(vertices, dtype=np.float64)
    origin = np.asarray(center, dtype=np.float64)
    angle = np.asarray(degrees, dtype=np.float64)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud)
            or origin.shape != (3,) or not np.isfinite(cloud).all()
            or not np.isfinite(origin).all() or angle.ndim != 0 or not np.isfinite(angle)):
        raise ValueError("Expected finite camera-space landmarks, yaw and a 3D center")
    angle = np.deg2rad(angle)
    delta = cloud - origin
    horizontal = (np.cos(angle)-1.)*delta[:, 0] + np.sin(angle)*delta[:, 2]
    return np.column_stack((horizontal, np.zeros_like(horizontal)))

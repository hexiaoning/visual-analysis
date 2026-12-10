"""Combine appearance hypotheses in a shared, interpolated coordinate system."""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates


def _grid(shape):
    return np.indices(shape, dtype=np.float32)[::-1].transpose(1, 2, 0)


def _sample(field, grid):
    coordinates = grid[..., ::-1].transpose(2, 0, 1)
    return np.stack([map_coordinates(field[..., k], coordinates, order=1, mode="nearest",
                                     prefilter=False) for k in range(2)], axis=-1)


def _bounded(field, limit):
    displacement = np.linalg.norm(field, axis=-1).max()
    dx = np.linalg.norm(np.diff(field, axis=1), axis=-1).max()
    dy = np.linalg.norm(np.diff(field, axis=0), axis=-1).max()
    scale = min(1., limit/max(displacement, 1e-12), .45/max(np.hypot(dx, dy), 1e-12))
    return scale*field


def _inverse(grid, field, amount):
    source = grid.copy()
    for _ in range(10):
        source = grid - amount*_sample(field, source)
    return source


def consistent_flows(forward, backward, displacement_limit=2.4):
    """Limit two fields after checking how well their round trips close."""
    a, b = np.asarray(forward, np.float32), np.asarray(backward, np.float32)
    if (a.ndim != 3 or a.shape != b.shape or a.shape[-1] != 2 or min(a.shape[:2]) < 2
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.isfinite(displacement_limit) or displacement_limit <= 0):
        raise ValueError("Expected bounded compatible two-dimensional displacement fields")
    grid = _grid(a.shape[:2])
    first_error = np.linalg.norm(a+_sample(b, grid+a), axis=-1)
    second_error = np.linalg.norm(b+_sample(a, grid+b), axis=-1)
    first_flow = _bounded(a*np.exp(-.5*first_error[..., None]**2), displacement_limit)
    second_flow = _bounded(b*np.exp(-.5*second_error[..., None]**2), displacement_limit)
    return first_flow, second_flow, .5*(first_error+second_error)


def registered_blend(first, second, forward, backward, weight, displacement_limit=2.4):
    """Render two inputs at an intermediate geometry and return their closure error.

    The forward field points from the first hypothesis to the second, with the
    reverse field defined on the second hypothesis. The field is relaxed where
    the two directions disagree, and its gradient is bounded before inversion.
    Camera validity is assessed after rendering.
    """
    left, right = np.asarray(first, np.float32), np.asarray(second, np.float32)
    a, b = np.asarray(forward, np.float32), np.asarray(backward, np.float32)
    if (left.ndim != 3 or left.shape[-1] != 3 or left.shape != right.shape
            or min(left.shape[:2]) < 2 or a.shape != (*left.shape[:2], 2) or b.shape != a.shape
            or not all(np.isfinite(x).all() for x in (left, right, a, b))
            or not 0 <= weight <= 1 or not np.isfinite(displacement_limit) or displacement_limit <= 0):
        raise ValueError("Expected compatible native rasters, finite displacement fields and a unit weight")
    grid = _grid(left.shape[:2])
    first_flow, second_flow, closure = consistent_flows(a, b, displacement_limit)
    src_a = _inverse(grid, first_flow, weight)
    src_b = _inverse(grid, second_flow, 1-weight)
    out_a = cv2.remap(left, src_a[..., 0], src_a[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
    out_b = cv2.remap(right, src_b[..., 0], src_b[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
    return (1-weight)*out_a + weight*out_b, closure

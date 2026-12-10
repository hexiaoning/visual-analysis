"""Retain source edits while suppressing the component a fitted camera measures."""

import numpy as np


def suppress_capture_response(edit, mobility, forward, adjoint, *, damping, diagonal=None, steps=32):
    """Apply a weighted, regularized camera-nullspace projection.

    Corrections with higher source mobility are cheaper. The fitted camera and
    its adjoint act on normalized image values. The optional diagonal is that of
    A W A.T, where A is the camera and W is the source mobility. An independent
    measurement check is still needed after rounding a candidate to RGB8.
    """
    edit = np.asarray(edit, np.float32)
    mobility = np.broadcast_to(np.asarray(mobility, np.float32), edit.shape)
    if (not edit.size or not np.isfinite(edit).all() or not np.isfinite(mobility).all()
            or np.any(mobility < 0.) or not np.isfinite(damping) or damping <= 0 or steps < 1):
        raise ValueError("Expected a finite source edit, nonnegative mobility and a positive solver budget")
    response = np.asarray(forward(edit), np.float32)
    if not response.size or not np.isfinite(response).all():
        raise ValueError("The camera returned an invalid response")
    if not np.any(response):
        return edit.copy()

    ridge = np.float32(damping)

    def normal(sensor):
        return forward(mobility * adjoint(sensor)) + ridge * sensor

    inverse = 1.
    if diagonal is not None:
        diagonal = np.broadcast_to(np.asarray(diagonal, np.float32), response.shape)
        if not np.isfinite(diagonal).all() or np.any(diagonal < 0.):
            raise ValueError("The camera preconditioner must have a finite nonnegative diagonal")
        inverse = np.reciprocal(diagonal + ridge)

    def inner(a, b):
        return float(np.sum(a * b, dtype=np.float64))

    dual = np.zeros_like(response)
    residual = response.copy()
    step_direction = inverse * residual
    energy = inner(residual, step_direction)
    tolerance = 1.e-10 * inner(response, response)
    for _ in range(steps):
        moved = normal(step_direction)
        curvature = inner(step_direction, moved)
        if curvature <= 0. or not np.isfinite(curvature):
            raise ArithmeticError("The fitted camera system is not positive definite")
        scale = np.float32(energy / curvature)
        dual += scale * step_direction
        residual -= scale * moved
        if inner(residual, residual) <= tolerance:
            break
        corrected = inverse * residual
        after = inner(residual, corrected)
        step_direction = corrected + np.float32(after / energy) * step_direction
        energy = after
    retained = edit - mobility * adjoint(dual)
    if not np.isfinite(retained).all():
        raise ArithmeticError("The camera compensation returned an invalid source")
    return retained

"""Change measured portrait geometry with a smooth, bounded inverse warp."""

import cv2
import numpy as np


def _radial_basis(queries, knots):
    difference = queries[:, None] - knots[None]
    squared = np.square(difference).sum(axis=2)
    return squared * np.log(np.maximum(squared, 1.e-12))


def _limit_displacement_gradient(field):
    dx = np.abs(np.diff(field, axis=1)).max(axis=(0, 1))
    dy = np.abs(np.diff(field, axis=0)).max(axis=(0, 1))
    fraction = min(1., .85 / max(float((dx + dy).max()), 1.e-9))
    return field * fraction, fraction


def _unit_support(support, shape):
    mask = np.asarray(support, dtype=np.float32)
    if (mask.shape != shape or min(shape) < 2 or not np.isfinite(mask).all()
            or mask.min() < 0. or mask.max() > 1.):
        raise ValueError("Expected an image-sized support with weights in [0, 1]")
    return mask


def portrait_landmark_displacement(shape, original, proposed, *, max_motion=24.):
    """Return an inverse displacement that keeps the image boundary fixed."""
    height, width = shape
    old = np.asarray(original, dtype=np.float64)
    new = np.asarray(proposed, dtype=np.float64)
    limits = np.array([width - 1, height - 1], dtype=np.float64)
    if (height < 24 or width < 24 or old.ndim != 2 or old.shape[1] != 2 or len(old) < 3
            or old.shape != new.shape or not np.isfinite(old).all() or not np.isfinite(new).all()
            or np.any(old < 0.) or np.any(old > limits)
            or not np.isfinite(max_motion) or max_motion <= 0):
        raise ValueError('Expected finite matching in-frame landmarks and positive maximum motion')
    move = new - old
    if not np.any(move):
        return np.zeros((height, width, 2), dtype=np.float32), 1.
    magnitude = np.linalg.norm(move, axis=1, keepdims=True)
    actual = np.clip(old + move * np.minimum(1., max_motion / np.maximum(magnitude, 1.e-9)), 0., limits)

    axis = np.linspace(0., 1., 5)
    edge = np.concatenate((np.column_stack((axis, np.zeros(5))),
                           np.column_stack((axis, np.ones(5))),
                           np.column_stack((np.zeros(3), axis[1:-1])),
                           np.column_stack((np.ones(3), axis[1:-1]))))
    controls = np.concatenate((actual / limits, edge))
    shifts = np.concatenate(((old - actual) / limits, np.zeros_like(edge)))
    affine = np.column_stack((np.ones(len(controls)), controls))
    kernel = _radial_basis(controls, controls) + 3.e-5 * np.eye(len(controls))
    system = np.block([[kernel, affine], [affine.T, np.zeros((3, 3))]])
    weights = np.linalg.solve(system, np.vstack((shifts, np.zeros((3, 2)))))

    # Evaluate on an evenly spaced grid and let OpenCV interpolate the result.
    # A bound on the sum of absolute partial derivatives prevents local folds.
    small_w, small_h = min(65, width), min(65, height)
    x_grid = ((np.arange(small_w) + .5) * width / small_w - .5) / limits[0]
    y_grid = ((np.arange(small_h) + .5) * height / small_h - .5) / limits[1]
    x, y = np.meshgrid(x_grid, y_grid)
    query = np.column_stack((x.ravel(), y.ravel()))
    evaluation = np.column_stack((_radial_basis(query, controls), np.ones(len(query)), query))
    coarse = ((evaluation @ weights) * limits).reshape(small_h, small_w, 2).astype(np.float32)
    dense = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    edge_x = np.minimum(np.arange(width), np.arange(width)[::-1])
    edge_y = np.minimum(np.arange(height), np.arange(height)[::-1])
    distance = np.minimum(edge_x[None, :], edge_y[:, None])
    taper = np.minimum(1., distance / 18.).astype(np.float32)
    dense *= (taper * taper * (3. - 2. * taper))[..., None]
    return _limit_displacement_gradient(dense)


def supported_landmark_displacement(shape, original, proposed, support, *, max_motion=12.):
    """Confine the inverse warp to a soft region while keeping it locally injective."""
    mask = _unit_support(support, shape)
    field, fraction = portrait_landmark_displacement(shape, original, proposed, max_motion=max_motion)
    field *= mask[..., None]
    bounded, remaining = _limit_displacement_gradient(field)
    return bounded, fraction * remaining


def supported_translation_displacement(support, offset):
    """Make a bounded inverse field for a forward translation within a soft mask."""
    mask = np.asarray(support, dtype=np.float32)
    shift = np.asarray(offset, dtype=np.float32)
    if mask.ndim != 2 or shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError("Expected a two-dimensional support and a finite x/y translation")
    mask = _unit_support(mask, mask.shape)
    return _limit_displacement_gradient(-mask[..., None] * shift)


def supported_affine_displacement(support, forward):
    """Build a locally injective inverse warp for an affine update within a soft region."""
    mask = np.asarray(support, dtype=np.float32)
    matrix = np.asarray(forward, dtype=np.float64)
    if (mask.ndim != 2 or matrix.shape != (2, 3) or not np.isfinite(matrix).all()
            or np.linalg.det(matrix[:, :2]) <= 1.e-6):
        raise ValueError("Expected a two-dimensional support and an orientation-preserving affine map")
    mask = _unit_support(mask, mask.shape)
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:, :2] -= np.eye(2)
    y, x = np.indices(mask.shape, dtype=np.float32)
    delta = cv2.transform(np.stack((x, y), axis=-1), inverse)
    return _limit_displacement_gradient(delta * mask[..., None])


def symmetric_layout_modes(layouts, active, *, reach=6.):
    """Return the median layout and two bounded directions from a set of estimates."""
    samples = np.asarray(layouts, dtype=np.float64)
    allowed = np.asarray(active)
    if (samples.ndim != 3 or samples.shape[2] != 2 or len(samples) < 2
            or allowed.shape != (samples.shape[1],) or allowed.dtype != np.bool_ or not allowed.any()
            or not np.isfinite(samples).all() or not np.isfinite(reach) or reach <= 0.):
        raise ValueError("Expected finite landmark layouts, an active-point mask, and positive reach")
    center = np.median(samples, axis=0)
    residuals = (samples[:, allowed] - center[allowed]).reshape(len(samples), -1)
    displacement = np.zeros_like(center)
    if np.any(residuals):
        direction = np.linalg.svd(residuals, full_matrices=False)[2][0]
        # Resolve the sign ambiguity for deterministic ordering of the two modes.
        pivot = int(np.argmax(np.abs(direction)))
        direction *= np.sign(direction[pivot])
        points = direction.reshape(-1, 2)
        displacement[allowed] = points * (reach / np.linalg.norm(points, axis=1).max())
    return np.stack((center, center + displacement, center - displacement))


def warp_portrait_landmarks(image, original, proposed, *, max_motion=24.):
    """Resample a portrait using the inverse landmark displacement."""
    photo = np.asarray(image)
    if photo.ndim != 3 or photo.shape[-1] != 3 or photo.dtype != np.uint8:
        raise ValueError('Expected a BGR8 portrait')
    field, fraction = portrait_landmark_displacement(photo.shape[:2], original, proposed, max_motion=max_motion)
    y, x = np.indices(photo.shape[:2], dtype=np.float32)
    field += np.stack((x, y), axis=-1)
    result = cv2.remap(photo, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return result, fraction

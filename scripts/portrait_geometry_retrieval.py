"""Rank archived sharp proposals against a single quantized portrait observation."""

import cv2
import numpy as np


def block_means(image, side):
    """Return exact channel means for the 16px and 32px aligned portrait grids."""
    image = np.asarray(image)
    if image.shape != (512, 512, 3) or image.dtype != np.uint8 or side not in (16, 32):
        raise ValueError("Expected a 512px BGR8 image and a 16px or 32px grid")
    # The block sums and dyadic means are exact in float32 on both grids.
    return cv2.resize(image.astype(np.float32), (side, side), interpolation=cv2.INTER_AREA)


def _matching_inputs(observation, means, weights):
    raw = np.asarray(observation)
    means = np.asarray(means, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[2] != 3 or not raw.size or raw.dtype != np.uint8:
        raise ValueError("Expected a nonempty BGR8 observation")
    if means.ndim != 4 or means.shape[1:] != raw.shape or not len(means):
        raise ValueError("Expected proposal means matching the observation")
    if not np.isfinite(means).all() or means.min() < 0 or means.max() > 255:
        raise ValueError("Expected finite proposal means in [0, 255]")
    if (weights.shape != raw.shape[:2] or not np.isfinite(weights).all()
            or weights.min() < 0 or weights.max() <= 0):
        raise ValueError("Expected finite nonnegative raster weights with positive total")
    return raw, means, weights


def fit_exposure(observation, means, weights, *, min_gain=.15, max_gain=2.5):
    """Fit one positive gain per proposal and return gains and replay-space error.

    The search minimizes weighted squared distance to the inverse quantization
    intervals. The interval for observed 255 has no upper sensor constraint.
    The reported error measures the resulting correction in observed gray levels.
    """
    raw, means, weights = _matching_inputs(observation, means, weights)
    if not (0 < min_gain <= max_gain and np.isfinite(max_gain)):
        raise ValueError("Expected positive finite gain bounds in ascending order")

    target = raw.astype(np.float32).ravel()
    lower = np.maximum(target - .5, 0)
    # Values above the physical proposal ceiling never contribute a correction.
    upper = np.where(target == 255, 255 * max_gain, target + .5)
    weight = np.repeat(weights.ravel(), 3)
    weight = weight / weight.sum(dtype=np.float64)
    weighted_lower, weighted_upper = weight * lower, weight * upper
    active_upper = (target < 255) & (weight > 0)
    active_lower = (lower > 0) & (weight > 0)
    gains, error = np.empty(len(means), np.float32), np.empty(len(means), np.float32)
    for start in range(0, len(means), 128):
        portion = slice(start, start+128)
        x = means[portion].reshape(-1, raw.size)
        left = np.full((len(x), 1), 1. / max_gain, np.float32)
        right = np.full_like(left, 1. / min_gain)
        for _ in range(19):
            middle = (left + right) * .5
            below = np.maximum(lower * middle - x, 0.)
            above = np.maximum(x - upper * middle, 0.)
            # The convex distance has a monotone derivative in reciprocal gain.
            derivative = (below * weighted_lower - above * weighted_upper).sum(axis=1, keepdims=True)
            left = np.where(derivative < 0, middle, left)
            right = np.where(derivative >= 0, middle, right)
        # A flat optimum can span a quantizer bin. Choose its interior so the
        # float approximation does not land on the excluded half-up edge.
        exact_left = np.maximum(1. / max_gain, (x[:, active_upper] / upper[active_upper]).max(
            axis=1, initial=0.))
        exact_right = np.minimum(1. / min_gain, (x[:, active_lower] / lower[active_lower]).min(
            axis=1, initial=np.inf))
        exact_middle = (exact_left + exact_right) * .5
        reciprocal = np.where((exact_left < exact_right)[:, None], exact_middle[:, None], (left + right) * .5)
        gain = 1. / reciprocal[:, 0]
        distances = x - np.clip(x, lower * reciprocal, upper * reciprocal)
        gains[portion] = gain
        error[portion] = np.sqrt((np.square(distances) * weight).sum(axis=1)) * gain
    return gains, error


def fit_forward_exposure(observation, means, weights, *, min_gain=.15, max_gain=2.5):
    """Minimize weighted squared distance to the quantizer bins in sensor units.

    The derivative in gain is monotone because each distance to a fixed
    interval is convex. Saturated pixels have only one finite bound.
    """
    raw, means, weights = _matching_inputs(observation, means, weights)
    if not (0 < min_gain <= max_gain and np.isfinite(max_gain)):
        raise ValueError("Expected positive finite gain bounds in ascending order")
    raw = raw.ravel().astype(np.float64)
    low = np.where(raw == 0, -np.inf, raw-.5)
    high = np.where(raw == 255, np.inf, raw+.5)
    mass = np.repeat(weights.ravel().astype(np.float64), 3)
    mass /= mass.sum()
    gains = np.empty(len(means), np.float64)
    errors = np.empty_like(gains)
    for start in range(0, len(means), 128):
        portion = slice(start, start+128)
        points = means[portion].reshape(-1, len(raw)).astype(np.float64)
        left = np.full((len(points), 1), min_gain)
        right = np.full_like(left, max_gain)
        sensitivity = points*mass
        for _ in range(36):
            middle = (left+right)*.5
            observed = points*middle
            residual = observed-np.clip(observed, low, high)
            gradient = (residual*sensitivity).sum(axis=1, keepdims=True)
            left = np.where(gradient < 0, middle, left)
            right = np.where(gradient >= 0, middle, right)
        positive = (points > 0) & (mass > 0)
        lower_gains = np.divide(low, points, where=positive, out=np.full_like(points, -np.inf))
        upper_gains = np.divide(high, points, where=positive, out=np.full_like(points, np.inf))
        feasible_left = np.maximum(min_gain, lower_gains.max(axis=1))
        feasible_right = np.minimum(max_gain, upper_gains.min(axis=1))
        zero_block_conflict = (((points == 0) & (low > 0)) & (mass > 0)).any(axis=1)
        interior = (feasible_left < feasible_right) & ~zero_block_conflict
        optimum = np.where(interior, (feasible_left+feasible_right)*.5, (left[:, 0]+right[:, 0])*.5)
        observed = points*optimum[:, None]
        residual = observed-np.clip(observed, low, high)
        gains[portion] = optimum
        errors[portion] = np.sqrt((residual**2*mass).sum(axis=1))
    return gains, errors


def linearized_style_step(observation, means, changes, weights, gain, *, radius=1.25,
                          relative_gain_step=0.):
    """Fit a bounded combination of image-mean changes to the quantizer bins.

    Each row of `changes` describes the mean raster's change for a unit edit.
    The returned steps are a local proposal for the full renderer to verify.
    A positive `relative_gain_step` adds a final coordinate whose unit change
    increases gain by that fraction of its current value.
    """
    raw, base, weights = _matching_inputs(observation, np.asarray(means)[None], weights)
    changes = np.asarray(changes, dtype=np.float64)
    if (changes.ndim != 4 or changes.shape[1:] != raw.shape or not len(changes)
            or not np.isfinite(changes).all() or not np.isfinite(gain) or gain <= 0
            or not np.isfinite(radius) or radius <= 0
            or not np.isfinite(relative_gain_step) or relative_gain_step < 0):
        raise ValueError(
            "Expected finite directional changes, a positive gain and radius, and a nonnegative gain step"
        )

    if relative_gain_step:
        changes = np.concatenate((changes, base * relative_gain_step), axis=0)

    count = len(changes)
    matrix = changes.reshape(count, -1).T * gain
    start = base.ravel().astype(np.float64) * gain
    levels = raw.ravel().astype(np.float64)
    low = np.where(levels == 0, -np.inf, levels-.5)
    high = np.where(levels == 255, np.inf, levels+.5)
    mass = np.repeat(weights.ravel().astype(np.float64), 3)
    mass /= mass.sum()
    weighted = matrix.T * mass
    gram = weighted @ matrix
    damping = max(.001, .04*np.trace(gram)/count)
    step_size = 1. / (np.linalg.eigvalsh(gram)[-1] + damping)
    step = np.zeros(count, np.float64)
    for _ in range(48):
        predicted = start + matrix @ step
        residual = predicted - np.clip(predicted, low, high)
        gradient = weighted @ residual + damping * step
        step = np.clip(step - step_size * gradient, -radius, radius)
    return step


def quantized_replay_error(observation, means, weights, gain):
    """Return weighted RMSE to the observed quantizer intervals at a fixed gain."""
    raw, batch, mass = _matching_inputs(observation, np.asarray(means)[None], weights)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError('Expected a positive finite gain')
    levels = raw.astype(np.float64)
    low = np.where(raw == 0, -np.inf, levels-.5)
    high = np.where(raw == 255, np.inf, levels+.5)
    sensor = batch[0].astype(np.float64)*gain
    residual = sensor-np.clip(sensor, low, high)
    return float(np.sqrt((np.square(residual)*mass[..., None]).sum()/(3.*mass.sum(dtype=np.float64))))


def replay_step_feedback(before, forecast, measured, radius):
    """Accept only measured replay gains and adjust the next style search radius."""
    errors = np.asarray((before, forecast, measured, radius), dtype=np.float64)
    if not np.isfinite(errors).all() or (errors[:3] < 0).any() or not .15 <= radius <= 1.5:
        raise ValueError('Expected finite replay errors and a radius in [0.15, 1.5]')
    actual = before-measured
    predicted = before-forecast
    accepted = bool(actual > 1.e-6)
    quality = actual/predicted if predicted > 1.e-6 else None
    if not accepted or quality is None or quality < .25:
        next_radius = max(.15, radius*.5)
    elif quality > .70:
        next_radius = min(1.5, radius*1.35)
    else:
        next_radius = radius
    return accepted, next_radius, quality


def decoupled_style_directions(directions, response, *, ridge=.035):
    """Compose edits that concentrate the measured response on one feature.

    Columns of `response` are the standardized changes from each unit edit.
    Rows enumerate the same features as the original directions.
    """
    directions = np.asarray(directions, dtype=np.float64)
    response = np.asarray(response, dtype=np.float64)
    if (directions.ndim != 2 or not all(directions.shape)
            or response.shape != (len(directions), len(directions))
            or not np.isfinite(directions).all() or not np.isfinite(response).all()
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected finite directions, square measured responses and positive damping")

    energy = np.square(directions).sum(axis=1)
    if np.any(energy <= 0):
        raise ValueError("Expected nonzero style directions")
    count = len(directions)
    damping = ridge*max(1e-6, np.square(response).sum()/count)
    penalty = np.eye(count) + directions@directions.T/energy.mean()
    coefficients = np.linalg.solve(response.T@response+damping*penalty, response.T).T
    combined = coefficients@directions
    norm = np.linalg.norm(combined, axis=1)
    ratio = np.divide(np.sqrt(energy), norm, out=np.ones(count), where=norm>0)
    ceiling = 3./np.maximum(1e-12, np.abs(coefficients).max(axis=1))
    return combined*np.minimum(ratio, ceiling)[:, None]


def edge_mismatch(observation, means, gains, weights):
    """Compare signed brightness edges after simulating each exposure and clipping."""
    raw, means, weights = _matching_inputs(observation, means, weights)
    gains = np.asarray(gains, dtype=np.float32)
    if gains.shape != (len(means),) or not np.isfinite(gains).all() or gains.min() <= 0:
        raise ValueError("Expected one finite positive gain per proposal")
    bgr_coefficients = np.array([.114, .587, .299], np.float32)
    expected = raw.astype(np.float32) @ bgr_coefficients
    horizontal = np.sqrt(weights[:, :-1] * weights[:, 1:])
    vertical = np.sqrt(weights[:-1] * weights[1:])
    target = np.r_[(np.diff(expected, axis=1) * horizontal).ravel(),
                   (np.diff(expected, axis=0) * vertical).ravel()]
    length = np.linalg.norm(target)
    errors = np.empty(len(means), np.float32)
    for start in range(0, len(means), 128):
        portion = slice(start, start+128)
        replay = np.clip(means[portion] * gains[portion, None, None, None], 0., 255.) @ bgr_coefficients
        visible_edges = np.concatenate(((np.diff(replay, axis=2) * horizontal).reshape(len(replay), -1),
                                        (np.diff(replay, axis=1) * vertical).reshape(len(replay), -1)), axis=1)
        errors[portion] = 1. - (visible_edges @ target) / np.maximum(
            .001, np.linalg.norm(visible_edges, axis=1) * length)
    return errors


def ordinal_edge_mismatch(observation, means, weights):
    """Compare the direction of reliably visible edges despite differences in exposure."""
    raw, means, weights = _matching_inputs(observation, means, weights)
    bgr = np.array([.114, .587, .299], np.float32)
    observed = raw.astype(np.float32) @ bgr
    gallery = means @ bgr
    agreement = np.zeros(len(means), np.float32)
    total = 0.
    for horizontal, length in ((True, 1), (False, 1), (True, 2), (False, 2)):
        low = np.s_[:, :-length] if horizontal else np.s_[:-length, :]
        high = np.s_[:, length:] if horizontal else np.s_[length:, :]
        delta = observed[high] - observed[low]
        strength = np.minimum(1., np.maximum(0., np.abs(delta)-3.)/18.)
        spatial = np.sqrt(weights[low]*weights[high]) * strength
        signs = np.sign(gallery[(slice(None), *high)] - gallery[(slice(None), *low)])
        agreement += (signs * (np.sign(delta)*spatial)).sum(axis=(1, 2))
        total += float(spatial.sum())
    return .5 - .5*agreement/max(total, 1e-8)


def select_regional_hypotheses(sensor_errors, shape_scores):
    """Retain distinct seeds for sensor fit, whole shape, and each face region.

    Shape scores are ordered by whole face, eyes, nose, and mouth. A seed
    already retained by an earlier route does not consume another slot.
    """
    sensor_errors = np.asarray(sensor_errors, dtype=np.float64)
    shape_scores = np.asarray(shape_scores, dtype=np.float64)
    if (sensor_errors.ndim != 1 or len(sensor_errors) < 11
            or shape_scores.shape != (4, len(sensor_errors))
            or not np.isfinite(sensor_errors).all() or (sensor_errors < 0).any()
            or not np.isfinite(shape_scores).all()):
        raise ValueError("Expected sensor errors and four shape scores for at least eleven seeds")

    whole, *regions = shape_scores
    priorities = np.stack((-sensor_errors, whole, *(.4*whole+.6*region for region in regions)))
    available = np.ones(len(sensor_errors), dtype=bool)
    selected = {}
    for name, score, count in zip(('sensor', 'whole', 'eyes', 'nose', 'mouth'),
                                  priorities, (4, 4, 1, 1, 1), strict=True):
        order = np.argsort(-score, kind='stable')
        chosen = order[available[order]][:count]
        selected[name] = chosen.tolist()
        available[chosen] = False
    return selected

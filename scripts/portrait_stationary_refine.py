"""Single-frame stationary blur experiments. Offline evaluation, before RGB8 replay.

The capture model supplies a forward operator and its adjoint. The contrast
branch expects the local refiner's CHW feature layout and callable predictors.
"""
from dataclasses import dataclass

import cv2
import numpy as np

if __package__:
    from . import portrait_stationary_pair as pair
else:
    import portrait_stationary_pair as pair


def stencils():
    for y, x in ((0, 1), (1, 0), (1, 1), (1, -1)):
        kernel = np.zeros((3, 3), np.float32)
        kernel[1 + y, 1 + x] = kernel[1 - y, 1 - x] = 1.
        kernel[1, 1] = -2.
        yield kernel / (x*x + y*y)


def apply(x, kernel):
    return cv2.filter2D(x, -1, kernel, borderType=cv2.BORDER_CONSTANT)


def reweight(image, knee, power):
    terms = []
    for k in stencils():
        residual = apply(image, k)
        weights = (1. + np.mean(residual**2, axis=2, keepdims=True) / knee**2)**(-power)
        # Invalid curvature samples on the border must not bias the solution.
        if k[0].any():
            weights[[0, -1], :, :] = 0.
        if k[:, 0].any():
            weights[:, [0, -1], :] = 0.
        terms.append((k, weights))
    return terms


def curvature(x, terms):
    return sum(apply(w * apply(x, k), k) for k, w in terms)


def refine(camera, measured, anchor, precondition, ridge=.0002, penalty=.00055,
           knee=.016, power=.78, fidelity=.92, iterations=3, steps=22):
    """Return the correction, leaving clipping and replay to the caller."""
    if (anchor.shape != measured.shape or anchor.ndim != 3 or anchor.shape[2] != 3
            or min(anchor.shape[:2]) < 3 or anchor.dtype.kind != 'f'
            or not np.isfinite(anchor).all() or not np.isfinite(measured).all()
            or not np.isfinite([ridge, penalty, knee, power, fidelity]).all()
            or min(ridge, knee) <= 0. or min(penalty, power, fidelity) < 0.
            or min(iterations, steps) < 1):
        raise ValueError("Invalid optical reconstruction parameters")

    def inner(a, b):
        value = float(np.sum(a*b, dtype=np.float64))
        if not np.isfinite(value) or value < 0.:
            raise ArithmeticError("Invalid conjugate gradient energy")
        return value

    target = fidelity * camera.back(measured - camera.forward(anchor))
    delta = np.zeros_like(anchor)
    for _ in range(iterations):
        terms = reweight(anchor + delta, knee, power)

        def op(z):
            return camera.back(camera.forward(z)) + ridge * z + penalty * curvature(z, terms)

        residual = target - penalty * curvature(anchor, terms) - op(delta)
        direction = precondition(residual)
        value = inner(residual, direction)
        for _ in range(steps):
            if value < 1.e-13:
                break
            change = op(direction)
            energy = inner(change, direction)
            if energy == 0.:
                raise ArithmeticError("Singular optical reconstruction")
            scale = value / energy
            delta += scale * direction
            residual -= scale * change
            z = precondition(residual)
            nxt = inner(z, residual)
            direction = z + (nxt / value) * direction
            value = nxt
    if not np.isfinite(delta).all():
        raise ArithmeticError("Nonfinite optical solution")
    return delta


def condition(features, gain, radius=4.):
    """Scale the first two RGB triplets around the same mean and scale both residuals."""
    if (features.ndim != 3 or len(features) < 12 or min(features.shape) < 1
            or features.dtype.kind != 'f' or not np.isfinite(features).all()):
        raise ValueError("Expected finite CHW observations and inverse features")
    if not np.isfinite(gain) or gain <= 0 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid photometric transform")
    local = cv2.GaussianBlur(features[:3].transpose(1, 2, 0), (0, 0), radius).transpose(2, 0, 1)
    adapted = features.copy()
    offset = (1.-gain)*local
    adapted[:12] *= gain
    adapted[:3] += offset
    adapted[3:6] += offset
    return adapted


def undo(adapted, features, output, gain):
    if (features.shape != adapted.shape or output.shape != features[3:6].shape
            or not np.isfinite(output).all() or gain <= 0. or not np.isfinite(gain)):
        raise ValueError("Invalid refiner output")
    return features[3:6] + .5 + (output - (adapted[3:6] + .5))/gain


def contrast_anchor(features, predict, camera, observed, gain=.65):
    """Apply the learned RGB residual in original units and replay twice."""
    adapted = condition(features, gain)
    proposal = undo(adapted, features, predict(adapted), gain).transpose(1, 2, 0)
    if proposal.shape != observed.shape or not np.isfinite(observed).all():
        raise ValueError("Unaligned sensor input")
    for alpha in (1.05, .82):
        proposal = np.clip(proposal + alpha*camera.back(observed - camera.forward(proposal)), 0., 1.)
    if not np.isfinite(proposal).all():
        raise ArithmeticError("Nonfinite camera replay")
    base = features[3:6].transpose(1, 2, 0) + .5
    return base + 1.25*(proposal - base)


@dataclass(frozen=True)
class Proposal:
    family: str
    base: np.ndarray
    correction: np.ndarray
    replay: object
    specialist: object


def select(raw, proposals, compare, gate):
    """Select an aperture by quantized replay, then apply only its specialist.

    A proposal supplies a bound raster replay and a zero-argument callback for
    the contrast (disk) or curvature (motion) reconstruction. The callback
    must return normalized HWC RGB on the original grid.
    """
    if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3
            or min(raw.shape[:2]) < 8 or not np.isfinite(gate) or gate <= 0.):
        raise ValueError("Expected RGB8 image and positive appearance threshold")
    best = None
    for index, candidate in enumerate(proposals):
        if candidate.family not in ("motion", "disk"):
            raise ValueError("Unsupported aperture")
        trial = pair.probe(raw, candidate.base, candidate.correction, 1., candidate.replay)
        if trial is not None and (best is None or trial.rms < best[1].rms):
            best = index, trial, candidate
    if best is None:
        return None
    index, center, candidate = best
    floor = max(pair.detail(raw), 1.e-4)
    if candidate.family == "disk" and center.detail < 2.*floor:
        prediction = candidate.base, candidate.correction, candidate.replay
        dual = pair.choose(raw, [prediction], compare, gate)
        if dual is not None and len(dual.retained) == 2:
            return pair.Selection(index, center, dual.retained, dual.gaps)
    else:
        refined = candidate.specialist()
        item = pair.probe(raw, refined, np.zeros_like(refined), 1., candidate.replay)
        if item is not None and item.detail > floor:
            return pair.Selection(index, center, (item,), {})
    if center.detail <= floor:
        return None
    return pair.Selection(index, center, (center,), {})

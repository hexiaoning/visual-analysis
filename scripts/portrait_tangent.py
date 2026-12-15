"""Lagged diffusion along contours, with no preferred horizontal or vertical axis."""
from hashlib import sha256

import numpy as np
import cv2


def gradient(x):
    # Central differences within each 2x2 cell, plus the missing checkerboard mode.
    a, b = x[:-1, :-1], x[:-1, 1:]
    c, d = x[1:, :-1], x[1:, 1:]
    return .5*((d-a)+(b-c)), .5*((d-a)-(b-c)), .5*((a-b)+(d-c))


def transpose(fx, fy, mixed):
    out = np.zeros((fx.shape[0]+1, fx.shape[1]+1, fx.shape[2]), dtype=fx.dtype)
    out[:-1, :-1] = mixed-fx-fy
    out[:-1, 1:] += fx-fy-mixed
    out[1:, :-1] += fy-fx-mixed
    out[1:, 1:] += mixed+fx+fy
    return .5*out


def tangent_field(x, noise, power, radius, chroma):
    dx, dy, twist = gradient(x)
    gram = np.stack([(u*v).mean(axis=2) for u, v in ((dx, dx), (dy, dy), (dx, dy))], axis=2)
    if radius > 0.:
        gram = cv2.GaussianBlur(gram, (0, 0), radius)
    xx, yy, xy = np.moveaxis(gram, 2, 0)
    trace = xx+yy
    gap = np.hypot(xx-yy, 2.*xy)
    def weight(value):
        return (1.+np.maximum(0., value)/(noise*noise))**(-power)
    normal = weight(.5*(trace+gap))
    along = weight(.5*(trace-gap))
    center = .5*(normal+along)
    spread = .5*(normal-along)/np.maximum(gap, 1.e-12)
    a = (center+spread*(xx-yy))[..., None]
    b = (center-spread*(xx-yy))[..., None]
    c = (2.*xy*spread)[..., None]
    # Keep a nonzero penalty on the nullspace of the cell-averaged first derivatives.
    d = (.25*along+.75*weight((twist**2).mean(axis=2)))[..., None]

    def apply(z):
        if chroma:
            z = z+chroma*(z-z.mean(axis=2, keepdims=True))
        u, v, w = gradient(z)
        return transpose(a*u+c*v, c*u+b*v, d*w)
    return apply


def refine(sensor, observation, anchor, precondition, *, noise, power, radius, chroma,
           ridge, strength, fit, stages=(3, 7), inner=20):
    if (anchor.ndim != 3 or min(anchor.shape[:2]) < 2 or anchor.shape != observation.shape
            or anchor.shape[2] != 3 or anchor.dtype.kind != 'f' or not np.isfinite(anchor).all()
            or not np.isfinite(observation).all() or not stages or min(stages) < 1 or inner < 1
            or not np.isfinite([noise, power, radius, chroma, ridge, strength, fit]).all()
            or min(power, radius, chroma, strength, fit) < 0. or min(noise, ridge) <= 0.):
        raise ValueError("Invalid tangent refinement inputs")
    target = fit*sensor.back(observation-sensor.forward(anchor))
    pre = precondition(sensor, ridge, .5*strength)
    delta = np.zeros_like(anchor)
    def dot(u, v):
        return float(np.sum(u*v, dtype=np.float64))
    for step in range(1, max(stages)+1):
        field = tangent_field(anchor+delta, noise, power, radius, chroma)
        def op(z):
            return sensor.back(sensor.forward(z))+ridge*z+strength*field(z)
        r = target-strength*field(anchor)-op(delta)
        p = pre(r)
        val = dot(r, p)
        for _ in range(inner):
            if val < 1.e-14:
                break
            g = op(p)
            energy = dot(p, g)
            if not energy > 0.:
                raise ArithmeticError('Non-positive tangent energy')
            rate = val/energy
            delta += rate*p
            r -= rate*g
            z = pre(r)
            new = dot(r, z)
            p = z+(new/val)*p
            val = new
        if not np.isfinite(delta).all():
            raise ArithmeticError('Non-finite result')
        if step in stages:
            yield step, delta.copy()


def endpoints(params):
    """Use the same change in projected motion length at all four corners."""
    source = np.asarray(params, dtype=float)
    if (source.shape != (4, 3) or not np.isfinite(source).all()
            or np.any(source[:, (0, 2)] <= 0.)):
        raise ValueError("Expected four positive motion lengths and blur widths")
    for shift in (0., .115, .23, .36, .52, -.115):
        trial = source.copy()
        trial[:, 0] += shift
        if np.all(trial[:, 0] > 0.):
            yield dict(params=trial.tolist(), shift=shift)


def candidates(raw, infer, render, precondition, replay, *, compact=False):
    """Yield an internal proposal pool. Do not show each gain as a separate appearance.

    infer(raw) estimates four motion triples from pixels. render(raw, params)
    returns an optical inverse, a detail prediction (both float), and an exposure
    with forward/back operators. replay(params, RGB8) independently checks the
    quantized candidate against the same input and returns normalized RMS/peak.
    """
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 2:
        raise ValueError("Expected a nonempty RGB8 crop")
    observation = np.float32(raw)/255.
    mono = np.all(raw == raw[:, :, :1])
    seen = set()
    for trial in endpoints(infer(raw)):
        if compact and trial['shift'] not in (0., .23):
            continue
        params = np.asarray(trial['params'])
        base, target, sensor = render(raw, params.copy())
        if target.shape != raw.shape or base.shape != raw.shape:
            raise ValueError("Unaligned prediction")
        x = base+1.1*(target-base)
        if mono:
            x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
        _, delta = next(refine(sensor, observation, x, precondition, noise=.014, power=.78,
                               radius=.48, chroma=1.4, ridge=.00012, strength=.0019,
                               fit=.9, stages=(7,), inner=20))
        if compact:
            amounts = (1.16,) if trial['shift'] else (1.25,)
        else:
            amounts = (1.35, 1.6, 1.8, 2., 1.16, 1.)
        for amount in amounts:
            for factor in (1., .72, .48, .31, .2):
                scale = amount*factor
                photo = np.clip(x+scale*delta, 0., 1.)
                residual = sensor.forward(photo)-observation
                if np.abs(residual).max() > .0195 or np.mean(residual**2) > .0058**2:
                    continue
                image = np.uint8(np.rint(255.*photo))
                key = sha256(image.tobytes()).hexdigest()
                if key in seen or np.array_equal(image, raw):
                    continue
                rms, peak = replay(params.copy(), image)
                if not (0. <= rms <= .0055 and 0. <= peak <= .018):
                    continue
                seen.add(key)
                yield dict(**trial, scale=scale, sha256=key, rms=rms, peak=peak), image
                break


def representatives(raw, infer, render, precondition, replay, compare, threshold):
    """Prefer a slightly longer exposure only when replay needs no gain reduction.

    Compare the two surviving optical estimates with the same bidirectional
    landmark rule as the other research portfolios. Never fill a missing slot.
    """
    from portrait_visible_portfolio import Hypothesis, select

    proposals = list(candidates(raw, infer, render, precondition, replay, compact=True))
    # A failed exposure can appear distinct just because the replay backoff
    # removed much of its detail. Do not turn that into a second appearance.
    proposals = [item for item in proposals if item[0]['scale'] >= 1.]
    proposals.sort(key=lambda item: -item[0]['shift'])
    group = [Hypothesis(pic, np.asarray(r['params']), 'tangent', 1, r['rms'], r['peak'])
             for r, pic in proposals]
    kept, gaps = select(group, compare, threshold)
    return proposals[:len(kept)], gaps

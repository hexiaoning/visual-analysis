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


def exposure_cost(image, kernels):
    """Approximate the negative log density of the sensor image up to a constant.

    Penalize intensity jumps in the reconstruction and compensate for how much
    contrast the four-corner camera suppresses. Without the volume term, the
    smoothest inverse would have an unfair advantage.
    """
    k = np.asarray(kernels, dtype=np.float64)
    if (k.ndim != 3 or k.shape[0] != 4 or any(s % 2 != 1 or s > 63 for s in k.shape[1:])
            or not np.isfinite(k).all() or np.any(k < 0.) or np.any(k.sum((1, 2)) <= 0.)):
        raise ValueError("Expected four nonnegative centered exposure kernels")
    if image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError("Expected RGB8 for exposure comparison")
    y = (image.astype(np.float32)/255.).mean(axis=2)
    penalty = sum(np.mean((np.diff(y, axis=axis)**2+.000009)**.34) for axis in (0, 1))*.5
    # 5x5 quadrature over the bilinear camera field and reflected frequency pairs.
    field = np.zeros((4, 64, 64))
    v, u = [np.arange(-(n//2), n//2+1) % 64 for n in k.shape[1:]]
    field[:, v[:, None], u] = k/k.sum((1, 2), keepdims=True)
    t = (np.arange(5)+.5)/5
    i, j = [a.ravel() for a in np.meshgrid(t, t)]
    weights = np.array([(1.-i)*(1.-j), i*(1.-j), (1.-i)*j, i*j]).T
    transfer = np.einsum('ki,ixy->kxy', weights, np.fft.rfft2(field).real)
    slope = 4.*(np.sin(np.pi*np.fft.fftfreq(64))[:, None]**2
                + np.sin(np.pi*np.fft.rfftfreq(64))[None, :]**2)
    log_power = np.log(transfer**2+.00055*slope+1.e-7)
    volume = .25*(log_power[:, :, :-1].mean()+log_power[:, :, 1:].mean())
    return float(np.log(penalty)/.68+volume)


def consensus(raw, proposals, gaps, threshold, kernels, replay):
    """Merge a redundant pair only after checking support under intermediate optics."""
    required = {f'{side}:{part}' for side in (128, 256, 512)
                for part in ('eye-left', 'eye-right', 'nose', 'mouth')}
    if len(proposals) != 2 or not required.issubset(gaps):
        return None
    if any(not 0. <= gaps[key] <= threshold for key in required):
        return None
    (first, a), (second, b) = proposals
    long = np.asarray(first['params'], dtype=float)
    short = np.asarray(second['params'], dtype=float)
    # The pair differs only in motion length, so averaging angles isn't needed.
    if not np.array_equal(long[:, 1:], short[:, 1:]) or not np.all(long[:, 0] > short[:, 0]):
        return None
    gap = exposure_cost(a, kernels(long.copy()))-exposure_cost(b, kernels(short.copy()))
    if gap <= .005:
        return None
    picture = np.uint8(np.rint((a.astype(np.float32)+b)*.5))
    if any(np.array_equal(picture, old) for old in (raw, a, b)):
        return None
    params = .5*(long+short)
    rms, peak = replay(params.copy(), picture)
    if not (0. <= rms <= .0055 and 0. <= peak <= .018):
        return None
    note = dict(params=params.tolist(), shift=.5*(first['shift']+second['shift']),
                scale=.5*(first['scale']+second['scale']), rms=rms, peak=peak,
                sha256=sha256(picture.tobytes()).hexdigest(), cost_gap=gap,
                parents=[first['sha256'], second['sha256']])
    return note, picture


def representatives(raw, infer, render, precondition, replay, compare, threshold, *,
                    kernels=None, retry=None):
    """Prefer a slightly longer exposure only when replay needs no gain reduction.

    Compare the two surviving optical estimates with the same bidirectional
    landmark rule as the other research portfolios. If kernels(params) is given,
    replay must evaluate arbitrary supplied optics, including the midpoint.
    Optional retry(raw, initial) yields alternative four-corner estimates from
    this image alone. Consult it only when neither initial exposure is usable.
    """
    from portrait_visible_portfolio import Hypothesis, select

    def full_strength(params):
        pool = candidates(raw, lambda _: params, render, precondition, replay, compact=True)
        # A weakened fallback can look distinct simply because it lost detail.
        return [item for item in pool if item[0]['scale'] >= 1.]

    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 2:
        raise ValueError("Expected a nonempty RGB8 crop")
    initial = np.array(infer(raw), dtype=float, copy=True)
    proposals = full_strength(initial)
    if not proposals and retry is not None:
        for alternative in retry(raw, initial.copy()):
            proposals = full_strength(alternative)
            if proposals:
                break
    proposals.sort(key=lambda item: -item[0]['shift'])
    group = [Hypothesis(pic, np.asarray(r['params']), 'tangent', 1, r['rms'], r['peak'])
             for r, pic in proposals]
    kept, gaps = select(group, compare, threshold)
    if len(kept) == 1 and kernels is not None:
        fused = consensus(raw, proposals, gaps, threshold, kernels, replay)
        if fused is not None:
            return [fused], gaps
    return proposals[:len(kept)], gaps

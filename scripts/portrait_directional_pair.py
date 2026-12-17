"""Try a direction-conditioned shutter network without assuming a known motion angle."""
import cv2
import numpy as np

import portrait_exposure_states as temporal
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
import portrait_full_anchor as anchor
from portrait_exposure_transfer_detail import transfer
from portrait_screen_hypotheses import _bytes, _check, blur


def rotated(p, angle):
    if angle % 90 == 0:
        return np.ascontiguousarray(np.rot90(p, int(angle // 90)))
    m = cv2.getRotationMatrix2D((95.5, 95.5), float(angle), 1.)
    return cv2.warpAffine(p, m, (192, 192), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)


def hypotheses(raw, model):
    _check(raw)
    plane = shared.luminance(cv2.resize(raw, (192, 192), interpolation=cv2.INTER_AREA))/255.
    result = []
    for angle in (0, 45, 90, 135):
        aligned = rotated(plane, angle)
        a = model(aligned)
        b = model(aligned[:, ::-1])
        if a.shape != (4, 192, 192) or b.shape != a.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError('Invalid motion prediction')
        b = b[::-1, :, ::-1]
        # Use reflection as a second estimate of the same exposure in reverse.
        delta = ((a+b)*.5-aligned)*255.
        residual = np.stack([rotated(p, -angle) for p in delta])
        u, v = [rotated(x[3]-x[0], -angle)[58:152, 44:148] for x in (a, b)]
        signal = float((u*v).mean())
        score = 2.*signal/(float((u*u+v*v).mean())+1.e-6)
        result.append((angle, residual, score, signal))
    return sorted(result, key=lambda r: -r[3])


def _bracket(raw, center, guesses, scales):
    energy = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    for angle, residual, score, _ in guesses[:2]:
        if score < .8:
            continue
        delta = residual-np.average(residual, axis=0, weights=np.float32([1, 2, 2, 1]))
        for spread in scales:
            path = list(temporal.render(center, delta, 0., spread))
            a, b = path[0], path[-1]
            if not (detail.different(a, b) and detail.different(b, a)):
                continue
            for i in (0, 3):
                m = detail.assess(raw, path, i, path[i], energy)
                if m is None or m['moving_mean'] < .88 or m['correlation'] < .73:
                    break
            else:
                return (a, b), dict(axis_degrees=angle, reversal_score=score, spread_factor=spread)
            if spread <= 1.05:
                break
    return None


def _warp(center, guide, prior):
    """Transfer one shared prior along each endpoint's smoothly varying flow."""
    def plane(pic):
        u = shared.luminance(pic)
        return _bytes(127.+4.*(blur(u, 2.)-blur(u, 10.)))

    flow = cv2.calcOpticalFlowFarneback(plane(guide), plane(center), None, .5, 4, 39, 4, 7, 1.5, 0)
    x, y = np.meshgrid(*[np.arange(512, dtype=np.float32)]*2)
    dx, dy = [np.clip(blur(v, 7.), -9., 9.) for v in flow.transpose(2, 0, 1)]

    def remap(p):
        return cv2.remap(p, x+dx, y+dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)

    source = remap(center)
    gap = shared.luminance(guide)-shared.luminance(source)
    fixed = _bytes(source.astype('f')+(.7*blur(gap, 4.))[..., None])
    return fixed, transfer(fixed, remap(prior))


def revise(raw, rows, model, infer):
    """Replace a singleton only when both output looks have independent support."""
    _check(raw)
    if len(rows) != 1 or rows[0][0] != 2:
        return rows
    center = rows[0][1]
    _check(center)
    guesses = hypotheses(raw, model)
    coarse = _bracket(raw, center, guesses, (.55, .8, 1.05, 1.3))
    if coarse is None:
        return rows
    # Require support on the coarse grid first. Then minimize the excursion.
    guides, info = _bracket(raw, center, guesses, (.55, .8, 1.05, 1.10, 1.15, 1.2, 1.25, 1.3)) or coarse
    prior = shared.register(center, infer(center))
    textures = [_warp(center, guide, prior) for guide in guides]
    for level in (.25, .5, .75, 1.):
        a, b = [_bytes(s.astype('f')+level*(q.astype('f')-s.astype('f'))) for s, q in textures]
        if not (detail.different(a, b) and detail.different(b, a)):
            continue
        pics = {170: a, 173: b}
        values = anchor.measurements(raw, pics)
        if any(m['mean'] < .87 or m['min'] < .73 or m['correlation'] < .82
               or m['noise'] > .60*m['pre_detail'] for m in values.values()):
            continue
        return [(i, p, dict(values[i], **info, condition='directional-pair', texture_level=level))
                for i, p in pics.items()]
    return rows


def expand(raw, rows, direction_model, detail_model, devices, *, cpu=False):
    if len(rows) != 1 or rows[0][0] != 2:
        return rows, devices

    import portrait_generator_shapes as generator
    import portrait_style_feedback as style
    from portrait_shutter_recovery import prepare

    def process(device):
        model, hw = temporal.runner(direction_model, device)
        hardware = [devices, hw]

        def infer(photo):
            encode, decode, used = style.split_runner(detail_model, device, transform=generator.steer)
            hardware.append(used)
            neutral = generator.grid((), (0., 0., 0.))
            return decode((*encode(prepare(photo)), neutral))

        return revise(raw, rows, model, infer), hardware

    if not cpu:
        try:
            return process('GPU')
        except RuntimeError:
            pass
    return process('CPU')

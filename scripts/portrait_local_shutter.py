"""Optional native-resolution detail pass for a single retained middle view."""
import numpy as np

import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
from portrait_screen_hypotheses import _bytes, _check, blur


def residual(raw, infer):
    """Average the local prediction with the reversal of both spatial axes."""
    plane = shared.luminance(raw)/255.
    a = infer(plane)
    b = infer(plane[::-1, ::-1])
    if a.shape != plane.shape or b.shape != plane.shape or not np.isfinite([a, b]).all():
        raise ValueError('Expected two finite full-resolution luminance fields')
    return (a+b[::-1, ::-1])*127.5


def propose(raw, center, infer):
    _check(raw)
    _check(center)
    x, y = residual(raw, infer), residual(center, infer)
    v = shared.luminance(center)
    fine = blur(v, .7)-blur(v, 2.5)
    change = (x-blur(x, 3.5))+(y-blur(y, 3.5))+.34*fine
    return _bytes(center.astype(np.float32)+np.clip(change, -55., 55.)[..., None])


def needs_detail(photo, record):
    """Skip strong existing detail, near-static views and weak fine structure."""
    from portrait_projected_detail import texture_ratio

    return record['pre_detail'] < 4. and record['mean'] < .99 and texture_ratio(photo) >= .25


def target(rows):
    return next((k for k, (i, p, m) in enumerate(rows)
                 if i == 2 and 'projection' not in m and 'detail_source' not in m
                 and needs_detail(p, m)), None)


def accepted(m, base):
    return (m['mean'] >= .95 and m['min'] >= .80 and m['mid'] >= .82
            and m['correlation'] >= .90 and m['noise'] <= .55*m['pre_detail']
            and 1.03*base <= m['pre_detail'] <= min(1.55*base, 7.5))


def revise(raw, rows, infer):
    index = target(rows)
    if index is None:
        return rows
    i, p, old = rows[index]
    q = propose(raw, p, infer)
    m = anchor.measurements(raw, {i: q})[i]
    if not accepted(m, old['pre_detail']):
        return rows
    if not all(detail.different(other, q) and detail.different(q, other)
               for j, other, _ in rows if j != i):
        return rows
    result = list(rows)
    result[index] = (i, q, dict(m, condition='local-shutter', local_guide=p))
    return result


def expand(raw, rows, model_path, devices, *, cpu=False):
    if target(rows) is None:
        return rows, devices
    from portrait_exposure_states import runner

    def run(device):
        model, hw = runner(model_path, device)

        def infer(x):
            output = model(x)
            if output.shape != (1, 512, 512):
                raise ValueError('Expected a single local correction plane')
            return output[0]

        return revise(raw, rows, infer), [devices, hw]

    if not cpu:
        try:
            return run('GPU')
        except RuntimeError:
            pass
    return run('CPU')

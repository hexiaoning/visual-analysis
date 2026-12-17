"""Reconstruct a joint four-state shutter with a higher-resolution residual network."""
import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_shutter_detail as detail
import portrait_shared_appearance as shared
from portrait_screen_hypotheses import _bytes, _check, blur


def refine(raw, states, infer):
    _check(raw)
    if states.shape != (4, 192, 192) or not np.isfinite(states).all():
        raise ValueError('Expected four finite coarse motion states')
    x = cv2.resize(shared.luminance(raw), (384, 384), interpolation=cv2.INTER_AREA)/255.
    residuals = [cv2.resize(p/255., (384, 384), interpolation=cv2.INTER_CUBIC) for p in states]
    inputs = np.stack([x, *residuals])
    # Both orientations are the same experiment in opposite time order.
    first = infer(inputs)
    second = infer(inputs[[0, 4, 3, 2, 1], :, ::-1])
    if (first.shape != (4, 384, 384) or second.shape != first.shape
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError('Expected four finite high-resolution motion states')
    return (first+second[::-1, :, ::-1])*127.5


def render(raw, prediction, common=1., spread=1., fine=.25):
    _check(raw)
    center = prediction.mean(0)
    source = raw.astype(np.float32)
    y = shared.luminance(raw)
    high = y-blur(y, 1.1)
    for frame in prediction:
        d = common*center+spread*(frame-center)
        up = cv2.resize(d, (512, 512), interpolation=cv2.INTER_CUBIC)
        yield _bytes(source+np.clip(up+fine*high, -100., 100.)[..., None])


def align(p, prior):
    def plane(v):
        x = shared.luminance(v)
        z = blur(x, 2.2)-blur(x, 13.)
        return _bytes(127.+50.*z/np.sqrt(blur(z*z, 15.)+36.))
    flow = cv2.calcOpticalFlowFarneback(plane(p), plane(prior), None, .5, 4, 43, 4, 7, 1.5, 0)
    field = blur(flow, 8.)
    field *= np.minimum(1., 14./np.maximum(np.linalg.norm(field, axis=2, keepdims=True), .01))
    y, x = np.indices((512, 512), dtype=np.float32)
    return cv2.remap(prior, x+field[:, :, 0], y+field[:, :, 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)


def blend(p, prior):
    aligned = align(p, prior).astype('f')
    source = p.astype('f')
    a, b = [shared.luminance(blur(v, 2.4)-blur(v, 12.)) for v in (source, aligned)]
    aa, ab, bb = [blur(v, 9.) for v in (a*a, a*b, b*b)]
    support = np.clip(ab/np.sqrt((aa+4)*(bb+4)), 0., 1.)
    gain = np.clip(np.sqrt((aa+20.)/(bb+20.)), .58, 1.3)
    y, x = np.indices(a.shape, dtype='f')
    w = np.clip((1.55-np.hypot((x-256.)/133., (y-293.)/136.))/.45, 0, 1)
    low = blur(source, 8.)
    restored = low+gain[..., None]*(aligned-blur(aligned, 8.))
    weight = w*(.55+.45*support)
    correction = (restored-source)*weight[..., None]
    high = source-blur(source, 1.8)
    return [_bytes(source+m*correction+.35*high) for m in (.42, .76)]


def target(rows):
    return ([i for i, _, _ in rows] in ([2], [2, 60], [2, 130])
            and not any('projection' in m or 'detail_source' in m for _, _, m in rows))


def eligible(raw, rows):
    from portrait_local_shutter import needs_detail
    # Require missing detail in the estimate but usable fine structure in the input.
    return target(rows) and needs_detail(raw, rows[0][2])


def active(states):
    return np.std(states[0, 61:150, 48:144]-states[-1, 61:150, 48:144]) >= 4.5


def distinct(p, rows):
    return all(detail.different(p, q) and detail.different(q, p) for _, q, _ in rows)


def select(raw, rows, middle, ends):
    """Compare whole sets. A better middle view may collide with an existing endpoint."""
    original = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    path = [ends[0][0], *middle, ends[1][0]]
    extra = []
    for index, options in zip((0, 3), ends):
        for p in options:
            m = detail.assess(raw, path, index, p, original)
            if m is not None:
                seq = list(path)
                seq[index] = p
                m['exposure'] = _bytes(np.average(seq, axis=0, weights=[1, 2, 2, 1]))
                m['condition'] = 'motion-layer-end'
                extra.append((190+index, p, m))

    def extend(selection):
        result = list(selection)
        for item in extra:
            if len(result) == 4:
                break
            if all(j != item[0] for j, _, _ in result) and distinct(item[1], result):
                result.append(item)
        return result

    old = rows[0][2]
    records = anchor.measurements(raw, dict(enumerate(middle)))
    for i in sorted(records, key=lambda j: -records[j]['mid']):
        m = records[i]
        if (m['mean'] < max(.95, old['mean']) or m['min'] < .80 or m['mid'] < max(.82, old['mid'])
                or m['correlation'] < max(.92, old['correlation']) or m['noise'] > .55*m['pre_detail']
                or not .98*old['pre_detail'] <= m['pre_detail'] <= 1.55*old['pre_detail']):
            continue
        q = middle[i]
        current = [(191+i, q, dict(m, condition='motion-layer-center', local_guide=rows[0][1]))]
        current.extend(item for item in rows[1:] if distinct(item[1], current))
        revised = extend(current)
        if len(revised) >= len(rows):
            return revised
    return extend(rows)


def revise(raw, rows, states, infer, texture):
    if not eligible(raw, rows) or not active(states):
        return rows
    residual = refine(raw, states, infer)
    inner = list(render(raw, residual))
    outer = list(render(raw, residual, 1.45, 1.55, .45))
    prior = texture(raw)
    _check(prior)
    return select(raw, rows, [blend(inner[j], prior)[0] for j in (1, 2)],
                  [blend(outer[j], prior) for j in (0, 3)])


def runner(path, device):
    import openvino as ov
    options = {'INFERENCE_PRECISION_HINT': 'f32', 'PERFORMANCE_HINT': 'LATENCY'}
    if device == 'CPU':
        options['INFERENCE_NUM_THREADS'] = 2
    net = ov.Core().compile_model(str(path), device, options)
    req = net.create_infer_request()

    def infer(blob):
        req.infer([np.ascontiguousarray(blob[None], dtype=np.float32)])
        return req.get_output_tensor(0).data[0].copy()

    return infer, net.get_property('EXECUTION_DEVICES')


def texture_runner(model, device):
    import portrait_full_shadows as shadows
    import portrait_style_feedback as style
    import portrait_generator_shapes as generator
    import portrait_sharp_appearance as sharp
    import portrait_grid_views as grid
    encode, decode, hw = style.split_runner(model, device, transform=generator.steer)
    neutral = generator.grid((), (0., 0., 0.))

    def make(raw):
        clean = grid.filter_grid(raw)
        x = blur(np.float32(clean), 1.8)
        y = shared.luminance(x)
        lift = np.sqrt(255.*y)
        smooth = blur(lift, 19.)
        exposed = _bytes((lift+.36*(137.-smooth))[..., None]+.22*(x-y[..., None]))
        result = sharp.transfer(clean, decode((*encode(exposed), neutral)), 9.)
        if shadows.dark(raw):
            a = result.astype('f')/255.
            light = shared.luminance(a)
            result = _bytes(255.*(.75*a+.25*light[..., None])**.78)
        return result

    return make, hw


def expand(raw, rows, path, layer, gf, devices, *, cpu=False):
    from portrait_exposure_states import runner as coarse, states
    if not eligible(raw, rows):
        return rows, devices

    def run(device):
        model, hw = coarse(path, device)
        motion = states(raw, model)
        if not active(motion):
            return rows, [devices, hw]
        infer, high = runner(layer, device)
        texture, decoder = texture_runner(gf, device)
        return revise(raw, rows, motion, infer, texture), [devices, hw, high, decoder]

    if not cpu:
        try:
            return run('GPU')
        except RuntimeError:
            pass
    return run('CPU')

"""Offline conditional velocity sampler for 32px block observations.

The ONNX callable learns a distribution on mean-free 4x4 patches. Its output
is a guide for the portrait decoder, never a measurement of the original.
"""
import math
import cv2
import numpy as np

from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera


def _check(raw):
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected a single BGR8 32x32 block observation')


def condition(raw):
    _check(raw)
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    h = np.pad(g, 1, mode='edge')
    neighbors = [(h[y:y+32, x:x+32]-g)/40.
                 for x, y in ((1, 0), (1, 2), (0, 1), (2, 1))]
    return np.stack([(g-128.)/64., *neighbors])


def _center(x):
    return x-x.mean(axis=1, keepdims=True)


def fields(raw, run, *, pairs=3, steps=16, seed=718):
    """Antithetic noise and a neutral start, integrated from noise to data."""
    context = condition(raw)
    if (type(steps) is not int or not 2 <= steps <= 128 or type(pairs) is not int
            or not 1 <= pairs <= 6 or type(seed) is not int or seed < 0):
        raise ValueError('Invalid integration settings')
    noise = np.random.default_rng(seed).standard_normal((pairs, 16, 32, 32), dtype='f')
    state = _center(np.concatenate((np.zeros_like(noise[:1]), noise, -noise)))
    x = np.empty((len(state), 24, 32, 32), np.float32)
    x[:, 16:21] = context
    dt = math.pi/(2*steps)
    c, s = np.float32(math.cos(dt)), np.float32(math.sin(dt))
    for k in range(steps, 0, -1):
        a, b = math.cos(k*dt), math.sin(k*dt)
        x[:, :16] = state
        x[:, 21:] = np.float32([2*a-1, 2*b-1, 2*a*b])[:, None, None]
        v = run(x)
        if (not isinstance(v, np.ndarray) or v.shape != state.shape
                or v.dtype != np.float32 or not np.isfinite(v).all()):
            raise ValueError('Invalid velocity prediction')
        state = _center(c*state-s*v)
        if not np.isfinite(state).all() or abs(state).max() > 100.:
            raise ArithmeticError('Unstable velocity field')
    return state.reshape(-1, 4, 4, 32, 32).transpose(0, 3, 1, 4, 2).reshape(-1, 128, 128)*14.


def guides(raw, run, **kwargs):
    """Form luminance hypotheses, retaining chroma and block constraints."""
    residual = fields(raw, run, **kwargs)
    low = cv2.resize(raw.astype('f'), (128, 128), interpolation=cv2.INTER_CUBIC)
    camera = BlockMeanCamera(16)
    for field in residual:
        color = low+field[..., None]
        view = cv2.resize(color, (512, 512), interpolation=cv2.INTER_CUBIC)
        view = np.rint(view).clip(0., 255.).astype('uint8')
        yield camera.project_smooth(raw, view)


def generate(raw, anchor, run, decode, **kwargs):
    _check(raw)
    if (not isinstance(anchor, np.ndarray) or anchor.dtype != np.uint8
            or anchor.shape != (512, 512, 3) or not BlockMeanCamera(16).contains(raw, anchor)):
        raise ValueError('Invalid base candidate')
    for guide in guides(raw, run, **kwargs):
        decoded = decode(guide)
        yield project_face(raw, anchor, decoded)


def runner(model, device='CPU', pairs=3):
    """Use the same fixed batch for all integration steps on CPU or Intel GPU."""
    import openvino as ov

    if device not in ('CPU', 'GPU') or type(pairs) is not int or not 1 <= pairs <= 6:
        raise ValueError('Invalid velocity device or batch')
    core = ov.Core()
    net = core.read_model(str(model))
    net.reshape([1+2*pairs, 24, 32, 32])
    cfg = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32', PERF_COUNT=True)
    if device == 'CPU':
        cfg.update(INFERENCE_NUM_THREADS=2)
    compiled = core.compile_model(net, device, cfg)
    request = compiled.create_infer_request()

    def run(x):
        return request.infer([x], share_inputs=True, share_outputs=True)[compiled.output(0)]

    return run, request, compiled.get_property('EXECUTION_DEVICES')


def append(pics, points, initial, extra, infer):
    """Add novel draws without evicting any earlier candidate."""
    from portrait_appearance_radius import pairwise
    from portrait_expression_sampler import graph
    from portrait_phase_selection import retain
    from portrait_shape_statistics import locate
    from portrait_texture_alignment import descriptors

    ids = list(initial)
    n = len(pics)
    if (not n or not ids or len(set(ids)) != len(ids) or len(extra) > 12
            or any(type(i) is not int or not 0 <= i < n for i in ids)
            or np.shape(points) != (n, 98, 2) or not np.isfinite(points).all()):
        raise ValueError('Expected base indices and matching landmarks')
    # Include the anchor for the original relative quality measurements,
    # even if it was not in the previous set.
    indices = list(dict.fromkeys([0, *ids]))
    parts = [pics[j] for j in indices]+list(extra)
    pts = [np.float32(points[j]) for j in indices]+[locate(p, infer) for p in extra]
    states, record = graph(parts, pts)
    costs = pairwise(states, [descriptors(p) for p in parts])
    base = [indices.index(i) for i in ids]
    result = retain(costs, record, base, len(indices))
    mapping = indices+list(range(n, n+len(extra)))
    return dict(ids=[mapping[j] for j in result['ids']], indices=mapping,
                points=np.asarray(pts).tolist(), **record)


def predict(raw, guides_bank, upsample, decode, bank, response, model, residual,
            infer, prior, velocity, *, refine=False):
    """End-to-end single observation entry point. No access to clear references."""
    import portrait_phase_selection as phase

    _check(raw)
    base, info, labels = phase.previous.generate(
        raw, guides_bank, upsample, decode, bank, response, model, residual, infer)
    pool, report = phase.extend(raw, base, info, prior, infer)
    kept = phase.protect(base, info, pool, report)['ids']
    labels += [f'phase-{i+1}' for i in range(len(pool)-len(base))]
    extra = list(generate(raw, base[0], velocity, decode))
    if refine:
        from portrait_mark_alternatives import alternatives
        extra = [p for p, _ in alternatives(raw, extra)]
    result = append(pool, report['points'], kept, extra, infer)
    prefix = 'refined' if refine else 'velocity'
    labels += [f'{prefix}-{i+1}' for i in range(len(extra))]
    candidates = pool+extra
    return [(labels[j], candidates[j]) for j in result['ids']]

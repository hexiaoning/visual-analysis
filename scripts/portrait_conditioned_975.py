"""Compare four coherent predictions to a fixed independent anchor."""
import numpy as np
from portrait_context_975 import context

from portrait_patch_972 import features, render, select
from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


def compile_conditioned(params, device="CPU", size=512):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 1, size, size], dtype=np.float32)
    descriptor = op.parameter([1, 176], dtype=np.float32)
    g = descriptor
    for i in (0, 2):
        w = op.constant(params[f'gates.{i}.weight'])
        b = op.constant(params[f'gates.{i}.bias'])
        g = op.tanh(op.add(op.matmul(g, w, False, True), b))
    g = op.add(op.constant(np.float32(1.)), op.multiply(op.constant(np.float32(.6)), g))
    split = op.split(g, op.constant(np.int64(1)), 2)
    y = p
    for i, d in enumerate((1, 2, 3, 2, 1)):
        w = op.constant(params[f'local.{2*i}.weight'])
        b = op.constant(params[f'local.{2*i}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, w, [1, 1], [d, d], [d, d], [d, d]), b)
        if i < 4:
            y = op.prelu(y, op.constant(np.float32(.15)))
        if i in (0, 2):
            gain = op.reshape(split.output(i//2), op.constant(np.array([1, 16, 1, 1], 'i8')), False)
            y = op.multiply(y, gain)
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == "CPU":
        config['INFERENCE_NUM_THREADS'] = 2
    return ov.Core().compile_model(ov.Model([y], [p, descriptor]), device, config)


def descriptor(source):
    return context(np.rint(source.astype('f')@np.float32([.114, .587, .299])))[None]


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    anchor_net, net = models
    x = features(source)
    anchor = render(source, anchor_net([x])[0][0])[1]
    alternatives = render(source, net([x, descriptor(source)])[0][0])[1:]
    pics = np.stack([source, anchor, *alternatives])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    row = dict(guarded=False, fit=(feat@feat[0]).tolist(),
               edge=[float(edge_strength(q)) for q in pics],
               rms=float(np.sqrt(np.mean((alternatives.mean(0)-source)**2))))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, row
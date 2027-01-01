"""Compare four phase-averaged predictions to a fixed independent anchor."""
import numpy as np

from portrait_patch_972 import features, render, select
from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


def compile_polyphase(params, device="CPU", size=512):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 1, size, size], dtype=np.float32)
    if size % 2:
        raise ValueError("Expected even spatial dimensions")
    y = op.space_to_depth(p, 'depth_first', 2)
    for i, d in enumerate((1, 2, 3, 2, 1)):
        w = op.constant(params[f'{2*i}.weight'])
        b = op.constant(params[f'{2*i}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, w, [1, 1], [d, d], [d, d], [d, d]), b)
        if i != 4:
            y = op.prelu(y, op.constant(np.float32(.15)))
    y = op.depth_to_space(y, 'depth_first', 2)
    core = ov.Core()
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == "CPU":
        config['INFERENCE_NUM_THREADS'] = 2
    return core.compile_model(ov.Model([y], [p]), device, config)


def phase_average(net, x, channels=5):
    """Average aligned logits over four grid origins without wrapping edges."""
    total = np.zeros((channels, *x.shape[-2:]), np.float32)
    count = np.zeros_like(x[0])
    padded = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)), mode='reflect')
    h, w = x.shape[-2:]
    for dy in (0, 1):
        for dx in (0, 1):
            patch = np.ascontiguousarray(padded[:, :, dy:dy+h, dx:dx+w])
            logits = net([patch])[0][0]
            total[:, dy:, dx:] += logits[:, :h-dy, :w-dx]
            count[:, dy:, dx:] += 1
    return total / count


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    anchor_net, net = models
    x = features(source)
    anchor = render(source, anchor_net([x])[0][0])[1]
    alternatives = render(source, phase_average(net, x))[1:]
    pics = np.stack([source, anchor, *alternatives])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    row = dict(guarded=False, fit=(feat@feat[0]).tolist(),
               edge=[float(edge_strength(q)) for q in pics],
               rms=float(np.sqrt(np.mean((alternatives.mean(0)-source)**2))))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, row
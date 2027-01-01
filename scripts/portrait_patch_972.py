"""Five full-resolution residual maps from one crop, using OpenVINO."""
import cv2
import numpy as np

from portrait_contour_969 import screen_route
from portrait_branches import measured_features
from portrait_retain_anchor import distinct_views
from portrait_guided_phase import edge_strength


def compile_network(params, device="CPU", size=512):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 1, size, size], dtype=np.float32)
    y = p
    for i, d in enumerate((1, 2, 3, 2, 1)):
        w = op.constant(params[f'{2*i}.weight'])
        b = op.constant(params[f'{2*i}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, w, [1, 1], [d, d], [d, d], [d, d]), b)
        if i != 4:
            y = op.prelu(y, op.constant(np.float32(.15)))
    core = ov.Core()
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == "CPU":
        config['INFERENCE_NUM_THREADS'] = 2
    return core.compile_model(ov.Model([y], [p]), device, config)


def features(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR crop")
    gray = np.rint(image.astype('f')@np.float32([.114, .587, .299]))
    # Reflected context prevents the image boundary becoming an artificial edge.
    return ((gray-cv2.blur(gray, (15, 15)))/16.)[None, None]


def render(source, output):
    if output.shape != (5, 512, 512) or not np.isfinite(output).all():
        raise ValueError("Bad residual maps")
    value = source.astype('f')+32.*np.tanh(output)[..., None]
    return np.rint(value).clip(0, 255).astype(np.uint8)


def preference(training_hits):
    """Fit the order on separate videos. Break ties by complete coverage."""
    h = np.asarray(training_hits)
    if h.ndim != 3 or h.shape[1:] != (5, 4) or not len(h) or h.dtype != np.bool_:
        raise ValueError("Expected five heads and four binary reference scores")
    return (1+np.lexsort((-h.all(2).sum(0), -h.sum((0, 2))))).tolist()


def select(row, order, different):
    if sorted(order) != [1, 2, 3, 4, 5]:
        raise ValueError("Invalid head order")
    ids = []
    fit, sharp = row['fit'], row['edge']
    for j in order:
        if j != 1 and (fit[j] < .55 or not .90*sharp[1] <= sharp[j] <= 2.*sharp[1]):
            continue
        if all(different(j, k) for k in ids):
            ids.append(j)
    return ids


def candidates(source, net, order=(1, 2, 3, 4, 5)):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    predictions = render(source, net([features(source)])[0][0])
    pics = np.stack([source, *predictions])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    fit = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    different = distinct_views(pics, source)
    ids = select(dict(fit=fit, edge=sharp), order, different)
    rms = np.mean((predictions.mean(0)-source)**2)**.5
    return pics, dict(ids=ids, guarded=False, rms=float(rms), fit=fit.tolist(), edge=sharp)
"""Short-exposure hypotheses from a single aligned long exposure."""
from itertools import product

import cv2
import numpy as np

from portrait_screen_hypotheses import _check, _bytes, blur
from portrait_shared_appearance import luminance


def runner(path, device='CPU'):
    import openvino as ov

    if device not in ('CPU', 'GPU'):
        raise ValueError('Expected CPU or GPU')
    core = ov.Core()
    model = core.compile_model(str(path), device, {'INFERENCE_PRECISION_HINT': 'f32',
                                                   'PERFORMANCE_HINT': 'LATENCY'})
    req = model.create_infer_request()

    def one(plane):
        req.infer([np.ascontiguousarray(plane[None, None], dtype=np.float32)])
        return req.get_output_tensor(0).data[0].copy()

    return one, model.get_property('EXECUTION_DEVICES')


def orient(frames):
    """Resolve time reversal jointly over the entire face across all views."""
    if frames.shape != (4, 4, 192, 192) or not np.isfinite(frames).all():
        raise ValueError('Expected four finite predictions of four time states')
    small = frames[:, :, 52:158:2, 40:152:2]
    fields = small-small[:, ::-1]
    weights = (fields.reshape(4, -1) @ fields.reshape(4, -1).T).astype(np.float64)
    signs = np.array([[1, *x] for x in product((1, -1), repeat=3)])
    best = signs[np.argmax(((signs @ weights)*signs).sum(1))]
    return np.stack([p if s == 1 else p[::-1] for s, p in zip(best, frames)])


def predictions(raw, model):
    """Return one shared observation and the four inverse-transformed predictions."""
    _check(raw)
    thumb = cv2.resize(raw, (192, 192), interpolation=cv2.INTER_AREA)
    plane = luminance(thumb)/255.
    arrays = []
    for transpose, flip in product((False, True), repeat=2):
        x = plane.T if transpose else plane
        pred = model(x[:, ::-1] if flip else x)
        if pred.shape != (4, 192, 192):
            raise ValueError('Unexpected exposure output')
        if flip:
            pred = pred[:, :, ::-1]
        arrays.append(pred.transpose(0, 2, 1) if transpose else pred)
    return plane, np.stack(arrays)


def states(raw, model):
    plane, frames = predictions(raw, model)
    group = orient(frames)
    return 255.*(group.mean(axis=0)-plane)


def render(raw, residual, gain=1., spread=1.):
    """Transfer common restored contrast and the temporal component separately."""
    _check(raw)
    if (residual.shape != (4, 192, 192) or not np.isfinite(residual).all()
            or not 0. <= gain <= 2. or not 0. <= spread <= 3.):
        raise ValueError('Invalid temporal residual or weights')
    center = residual.mean(0)
    y = luminance(raw)
    # Preserve the original measured high frequencies at 512 pixels.
    high = y-blur(y, 1.25)
    for change in residual:
        delta = gain*center+spread*(change-center)
        addition = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
        yield _bytes(raw.astype(np.float32)+np.clip(addition+.25*gain*high, -80., 80.)[..., None])

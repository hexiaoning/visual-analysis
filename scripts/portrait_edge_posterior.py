"""Conditional edge and texture directions for the offline single-image generator."""
import cv2
import numpy as np

import portrait_joint_heads as joint


class EdgeModel:
    def __init__(self, path):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])
        if ([p.name for p in self.net.get_inputs()] != ['guide']
                or [p.name for p in self.net.get_outputs()] != ['fields']):
            raise ValueError("Expected a conditional edge model")

    def __call__(self, x):
        return self.net.run(['fields'], {'guide': x})[0]


def directions(center, predict):
    if center.shape != (128, 128, 3) or center.dtype != np.uint8:
        raise ValueError("Expected one 128px guide")
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    v = np.asarray(predict(gray[None, None].astype(np.float32)))
    if v.shape != (1, 5, 16, 32, 32) or v.dtype != np.float32 or not np.isfinite(v).all():
        raise ValueError("Invalid edge fields")
    if np.max(np.abs(v)) > 32.:
        raise ValueError("Out-of-range edge fields")
    offsets = (v[0]-v[0].mean(1, keepdims=True))*18.
    mean, *basis = offsets.reshape(5, 4, 4, 32, 32).transpose(0, 3, 1, 4, 2).reshape(5, 128, 128)
    yield mean
    # Two local and two wider excursions. The same direction conditions
    # both eyes, nose and mouth at once. No single-cell winner selection.
    for b, amplitude in zip(basis, (1., 1., 3., 3.)):
        yield mean-amplitude*b
        yield mean+amplitude*b


def guides(raw, predict, model):
    side = joint._side(raw)
    camera = joint.BlockMeanCamera(128//side)
    center = next(joint.candidates(raw, predict))
    y, x = np.indices((128, 128), np.float32)
    taper = np.clip(np.minimum.reduce([x-24, 103-x, y-36, 111-y])/9., 0., 1.)
    for detail in directions(center, model):
        image = center+(taper*60.*np.tanh(detail/60.))[..., None]
        out = camera.project_smooth(raw, np.uint8(np.clip(np.rint(image), 0., 255.)))
        if not camera.contains(raw, out):
            raise ArithmeticError("Guide projection failed")
        yield out

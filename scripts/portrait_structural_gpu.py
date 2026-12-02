"""GPU stencil for edge-aware portrait projection with resident edge weights."""

from functools import lru_cache

import numpy as np
import openvino as ov
from openvino import opset13 as op


@lru_cache(maxsize=4)
def _compile(shape, smoothness, contrast_weight):
    core = ov.Core()
    context = core.get_default_context("GPU")
    delta = op.parameter(shape, np.float32, name="correction")
    parameters = [delta]
    changes = []
    luminance = np.array([.114, .587, .299], np.float32)
    for axis in (1, 0):
        original = op.slice(delta, [0], [shape[axis]-1], [1], [axis])
        adjacent = op.slice(delta, [1], [shape[axis]], [1], [axis])
        difference = op.subtract(adjacent, original)
        plane = list(shape[:2])
        plane[axis] -= 1
        weight = op.parameter([*plane, 1], np.float32)
        parameters.append(weight)
        flux = op.multiply(difference, op.multiply(np.float32(smoothness), weight))
        if contrast_weight:
            sign, room = (op.parameter(plane, np.float32) for _ in range(2))
            parameters.extend((sign, room))
            intensity = op.reduce_sum(op.multiply(difference, luminance), [2], False)
            deficit = op.minimum(np.float32(0.), op.add(op.multiply(sign, intensity), room))
            contrast = op.unsqueeze(op.multiply(deficit, sign), [2])
            flux = op.add(flux, op.multiply(np.float32(contrast_weight) * luminance, contrast))
        pad = np.zeros(3, dtype=np.int64)
        pad[axis] = 1
        zero = np.zeros_like(pad)
        positive = op.pad(flux, pad, zero, "constant", np.float32(0.))
        negative = op.pad(flux, zero, pad, "constant", np.float32(0.))
        changes.append(op.subtract(positive, negative))
    gradient = op.add(op.add(delta, changes[0]), changes[1])
    model = ov.Model([gradient], parameters, "portrait structural gradient")
    compiled = core.compile_model(model, context, {
        "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32", "PERF_COUNT": True})
    return core, context, compiled


class StructuralGpuGradient:
    def __init__(self, shape, terms, smoothness, contrast_weight):
        _, context, compiled = _compile(shape, smoothness, contrast_weight)
        self.request = compiled.create_infer_request()
        self.output = compiled.output(0)
        weights = [value for term in terms for value in (term if contrast_weight else term[:1])]
        for i, value in enumerate(weights, 1):
            array = np.ascontiguousarray(value, dtype=np.float32)
            remote = context.create_tensor(ov.Type.f32, ov.Shape(list(array.shape)), {})
            remote.copy_from(ov.Tensor(array, shared_memory=True))
            self.request.set_tensor(compiled.input(i).get_any_name(), remote)
        self.devices = compiled.get_property("EXECUTION_DEVICES")

    def __call__(self, delta):
        pixels = np.ascontiguousarray(delta, dtype=np.float32)
        self.request.set_input_tensor(0, ov.Tensor(pixels, shared_memory=True))
        return self.request.infer(share_outputs=True)[self.output]

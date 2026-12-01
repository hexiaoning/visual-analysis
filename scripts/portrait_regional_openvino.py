"""Batch regional matching on OpenVINO with the same scores as the NumPy path."""

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from portrait_regional_retrieval import OFFSETS, regional_inputs
from portrait_thumbnail_registration import shape_descriptors


def _constant(values):
    return ops.constant(np.asarray(values, dtype=np.float32))


def _indices(values):
    return ops.constant(np.asarray(values, dtype=np.int32))


def _normalized_dot(values, anchor):
    axis = _indices([-1])
    dot = ops.reduce_sum(ops.multiply(values, anchor), axis, False)
    squares = ops.reduce_sum(ops.multiply(values, values), axis, False)
    return ops.divide(dot, ops.maximum(ops.sqrt(squares), _constant(1.e-5)))


def _translation_grid(side):
    """Give the four bilinear contributors for each bounded shift."""
    yy, xx = np.mgrid[:side, :side].astype(np.float32)
    xx = np.clip(xx[None] - OFFSETS[:, 0, None, None], 0, side-1)
    yy = np.clip(yy[None] - OFFSETS[:, 1, None, None], 0, side-1)
    left, top = np.floor(xx).astype(np.int32), np.floor(yy).astype(np.int32)
    right, bottom = np.minimum(left+1, side-1), np.minimum(top+1, side-1)
    horizontal, vertical = xx-left, yy-top
    return (
        (top*side+left, (1-horizontal)*(1-vertical)),
        (top*side+right, horizontal*(1-vertical)),
        (bottom*side+left, (1-horizontal)*vertical),
        (bottom*side+right, horizontal*vertical),
    )


def _model(side, count):
    size = side**2
    grid = np.arange(size, dtype=np.int32).reshape(side, side)
    left, right = grid[:, :-1].ravel(), grid[:, 1:].ravel()
    top, bottom = grid[:-1, :].ravel(), grid[1:, :].ravel()
    feature_size = size + len(left) + len(top)
    pixels = ops.parameter((count, size), np.float32, name='pixels')
    weights = ops.parameter((4, size), np.float32, name='weights')
    anchor = ops.parameter((4, feature_size), np.float32, name='anchor')
    edges_axis = _indices(-1)
    reduction_axis = _indices([-1])
    translated = []
    for indices, coefficients in _translation_grid(side):
        sample = ops.gather(pixels, _indices(indices.reshape(len(OFFSETS), size)), _indices(1))
        translated.append(ops.multiply(sample, _constant(coefficients.reshape(len(OFFSETS), size))))
    upper_left, upper_right, lower_left, lower_right = translated
    moved = ops.add(ops.add(upper_left, upper_right), ops.add(lower_left, lower_right))

    def gradient_axis(values, low, high):
        return ops.subtract(ops.gather(values, _indices(high), edges_axis),
                            ops.gather(values, _indices(low), edges_axis))

    dx = gradient_axis(moved, left, right)
    dy = gradient_axis(moved, top, bottom)
    penalty = _constant(.035*np.square(OFFSETS).sum(axis=1))
    outputs = []
    for region in range(4):
        weight = ops.gather(weights, _indices(region), _indices(0))
        target = ops.gather(anchor, _indices(region), _indices(0))
        mass = ops.reduce_sum(weight, reduction_axis, False)
        mean = ops.divide(ops.reduce_sum(ops.multiply(moved, weight), reduction_axis, True), mass)
        tones = ops.multiply(ops.subtract(moved, mean), ops.sqrt(weight))

        def edge_weight(low, high):
            first = ops.gather(weight, _indices(low), edges_axis)
            second = ops.gather(weight, _indices(high), edges_axis)
            return ops.sqrt(ops.multiply(ops.add(first, second), _constant(.5)))

        edges = ops.concat((ops.multiply(dx, edge_weight(left, right)),
                            ops.multiply(dy, edge_weight(top, bottom))), axis=-1)
        target_tones = ops.gather(target, _indices(np.arange(size)), edges_axis)
        target_edges = ops.gather(target, _indices(np.arange(size, feature_size)), edges_axis)
        score = ops.add(ops.multiply(_normalized_dot(tones, target_tones), _constant(np.sqrt(.28))),
                        ops.multiply(_normalized_dot(edges, target_edges), _constant(np.sqrt(.72))))
        outputs.append(ops.unsqueeze(ops.subtract(score, penalty), reduction_axis))
    return ov.Model([ops.concat(outputs, axis=-1)], [pixels, weights, anchor], f'portrait_regions_{side}')


class OpenVinoRegionalMatcher:
    """Score a gallery by reusing a fixed-size infer request across its batches."""

    def __init__(self, side, device, *, batch_size=128, profiling=False):
        if side not in (16, 32) or batch_size < 1:
            raise ValueError('Expected a 16px or 32px observation and a positive batch size')
        self.side = side
        self.batch_size = batch_size
        config = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32',
                  'PERF_COUNT': profiling}
        if device == 'CPU':
            config['INFERENCE_NUM_THREADS'] = 3
        self.compiled = ov.Core().compile_model(_model(side, batch_size), device, config)
        self.request = self.compiled.create_infer_request()

    def scores(self, observed, replay, region_weights):
        observed, replay, masks = regional_inputs(observed, replay, region_weights)
        if len(observed) != self.side or len(masks) != 4:
            raise ValueError('Expected the compiled raster size and four region weights')
        size = self.side**2
        masks_flat = np.ascontiguousarray(masks.reshape(4, size))
        anchors = np.stack([shape_descriptors(observed[None], mask)[0] for mask in masks])
        best = np.empty((len(replay), 4), dtype=np.float32)
        shifts = np.empty((len(replay), 4, 2), dtype=np.float32)
        for start in range(0, len(replay), self.batch_size):
            tail = min(start+self.batch_size, len(replay))
            count = tail-start
            pixels = np.zeros((self.batch_size, size), dtype=np.float32)
            pixels[:count] = replay[start:tail].reshape(count, size)
            result = self.request.infer({self.compiled.input(0): pixels,
                                         self.compiled.input(1): masks_flat,
                                         self.compiled.input(2): anchors})[self.compiled.output(0)][:count]
            best[start:tail] = result.max(axis=1)
            shifts[start:tail] = OFFSETS[result.argmax(axis=1)]
        return best, shifts

"""Learn expression directions on independent aligned faces, without identity labels."""
import cv2
import numpy as np

import portrait_shape_statistics as geometry
import portrait_style_feedback as feedback


def predictors(pic, points):
    """Regress out pose, scale and simple lighting statistics along with shape."""
    eyes, u, _, scale = geometry.frame(points)
    x, y = eyes.mean(0)
    pose = (x, y, scale, u[1], points[54, 0]-x, points[54, 1]-y)
    lower = pic[168:416, 128:384].astype(np.float32)
    color = lower.mean(axis=(0, 1))
    lighting = (lower.std(), lower[:, :128].mean()-lower[:, 128:].mean())
    return np.r_[geometry.measurements(points), pose, color, lighting]


def weights(records):
    x = np.asarray(records, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 17 or len(x) < 36 or not np.isfinite(x).all():
        raise ValueError("Need at least 36 valid geometry records")
    normalized = (x-x.mean(0))/np.maximum(x.std(0), 1.e-4)
    z = np.clip(normalized, -2.5, 2.5)
    z -= z.mean(0)
    regression = np.linalg.solve(z.T@z+.18*len(x)*np.eye(z.shape[1]), z.T)
    # Eye opening, nose width, lip opening and lip curvature (with smile width).
    directions = regression[[0, 2, 4, 5]].copy()
    directions[3] += .45*regression[3]
    return directions.astype(np.float32)


def train(read, names, infer, encode, count=128, progress=None, *,
          describe=None, regress=None):
    """Sum the fitted slopes in a streaming pass. No per-photo features are kept."""
    if len(set(names)) != len(names) or not isinstance(count, int) or count < 36:
        raise ValueError("Expected distinct training files and a sufficient budget")
    if describe is None:
        describe = predictors
    if regress is None:
        regress = weights
    accepted, rows = [], []
    for name in names:
        pic = read(name)
        points = geometry.locate(pic, infer)
        try:
            row = describe(pic, points)
        except ValueError:
            continue
        accepted.append(name)
        rows.append(row)
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError("Insufficient usable training portraits")
    coeff = regress(rows)
    slopes = []
    for j, name in enumerate(accepted):
        features = encode(read(name))
        if not slopes:
            slopes = [np.zeros((4, *a.shape[1:]), np.float32) for a in features]
        for output, a in zip(slopes, features, strict=True):
            for direction, strength in enumerate(coeff[:, j]):
                output[direction] += strength*a[0]
        if progress and (j+1) % 16 == 0:
            progress(j+1)
    return slopes, accepted, np.asarray(rows)


def encoder(model, device, *, include_fine=False):
    """Stop at the 64- or 128-pixel modulation layer during the fitting pass."""
    import openvino as ov
    core = ov.Core()
    graph, _ = feedback._graphs(core.read_model(str(model)))
    count = 11 if include_fine else 9
    partial = ov.Model([port.get_node().input_value(0) for port in graph.outputs[:count]],
                       graph.get_parameters(), 'expression_training')
    compiled = core.compile_model(partial, device, dict(
        PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32'))
    request = compiled.create_infer_request()

    def run(pic):
        tensor = cv2.dnn.blobFromImage(pic, 1/127.5, mean=(127.5,)*3, swapRB=True)
        out = request.infer([tensor], share_inputs=True, share_outputs=True)
        return tuple(out[p] for p in compiled.outputs)
    return run, compiled.get_property('EXECUTION_DEVICES')

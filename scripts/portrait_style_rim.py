"""Paired intervention on GFPGAN's style codes, for offline evaluation."""
import numpy as np


def direction(pairs):
    x = np.asarray(pairs, 'f')
    if (x.ndim != 4 or x.shape[1:] != (2, 16, 512) or len(x) < 2
            or not np.isfinite(x).all()):
        raise ValueError("Expected paired 16x512 style codes")
    delta = x[:, 1]-x[:, 0]
    return np.mean(delta, axis=0, keepdims=True)


def style(model):
    codes = [n for n in model.get_ordered_ops()
             if n.friendly_name == '/network/Reshape_1']
    if len(codes) != 1 or tuple(codes[0].output(0).shape) != (1, 16, 512):
        raise ValueError("Unexpected GFPGAN encoder")
    return codes[0].output(0)


def encoder(model):
    import openvino as ov
    return ov.Model([style(model)], model.get_parameters())


def adjustable(model):
    import openvino as ov
    from openvino import opset13 as op
    codes = style(model)
    uses = list(codes.get_target_inputs())
    if len(uses) != 16:
        raise ValueError("Unexpected style fan-out")
    shift = op.parameter([1, 16, 512], np.float32, name='style_offset')
    adjusted = op.add(codes, shift)
    for port in uses:
        port.replace_source_output(adjusted.output(0))
    return ov.Model(model.outputs, [*model.get_parameters(), shift])


def replay(raw, candidate, vector):
    """Fit a shared translation blur; compare signed edges on the observed crop."""
    import cv2
    v = np.asarray(vector, 'f')
    if (v.shape != (2,) or not np.isfinite(v).all() or np.linalg.norm(v) > 64.01
            or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                   for p in (raw, candidate))):
        raise ValueError("Invalid motion or portrait")
    def luminance(p):
        return cv2.cvtColor(p[112:480, 56:456], cv2.COLOR_BGR2GRAY).astype('f')

    def descriptor(p):
        low = cv2.GaussianBlur(p, (0, 0), 1.6)
        grad = np.stack([cv2.Sobel(low, -1, j, 1-j) for j in (0, 1)], -1)
        regions = []
        for x, y, width in ((72, 80, 128), (200, 80, 128), (140, 156, 120), (120, 218, 160)):
            g = grad[y:y+88, x:x+width].ravel()
            regions.append(g/max(float(np.linalg.norm(g)), 1.e-6))
        return np.concatenate(regions)*.5

    target = descriptor(luminance(raw))
    src = luminance(candidate)
    scores = []
    for factor in (0., .5, 1., 1.5, 2.):
        a = np.eye(2, 3, dtype='f')
        blurred = np.zeros_like(src)
        for t in np.linspace(-.5, .5, 13):
            a[:, 2] = v*factor*t
            blurred += cv2.warpAffine(src, a, src.shape[::-1], borderMode=cv2.BORDER_REFLECT_101)
        scores.append(float(target@descriptor(blurred/13.)))
    return scores

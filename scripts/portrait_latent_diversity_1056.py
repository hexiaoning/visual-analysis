"""Probe early GFPGAN styles using directions estimated from one input."""
import cv2
import numpy as np


def variations(codes, count=3):
    """Keep the late texture styles constant. Scale by observed style spread."""
    x = np.asarray(codes, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 8192 or not np.isfinite(x).all() or count < 1:
        raise ValueError("expected finite GFPGAN codes")
    if len(x) < 2:
        raise ValueError("need an anchor and probes")
    anchor = x[:1]
    diff = (x[1:, :4096] - anchor[:, :4096]).astype('d')
    _, s, axes = np.linalg.svd(diff, full_matrices=False)
    yield anchor.copy()
    for strength in (1.25, 2.5):
        for a, length in zip(axes[:count], s[:count]):
            if length <= max(1.e-6, s[0] * .01):
                continue
            a = a if a[np.argmax(abs(a))] >= 0 else -a
            for sign in (1, -1):
                out = anchor.copy()
                out[:, :4096] += sign * strength * a * length / np.sqrt(len(diff))
                yield out


def sample(path, seed, device="CPU"):
    import openvino as ov
    from restore_portrait_set import restored_pixels
    core = ov.Core()
    graph = core.read_model(str(path))
    node, = [op for op in graph.get_ordered_ops()
             if op.get_type_name() == "MatMul" and list(op.output(0).shape) == [1, 8192]]
    code = node.output(0)
    consumers = list(code.get_target_inputs())
    encoder = ov.Model([code], graph.get_parameters())
    style = ov.opset13.parameter([1, 8192], np.float32)
    for port in consumers:
        port.replace_source_output(style.output(0))
    decoder = ov.Model(graph.get_results(), graph.get_parameters() + [style])
    cfg = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"}
    if device == "CPU":
        cfg["INFERENCE_NUM_THREADS"] = 4
    encode = core.compile_model(encoder, device, cfg)
    def blob(x):
        return cv2.dnn.blobFromImage(x, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
    probes = [seed, cv2.flip(seed, 1), cv2.GaussianBlur(seed, (0, 0), 24)]
    for dx, dy in [(20, 0), (-20, 0), (0, 20), (0, -20)]:
        probes.append(cv2.warpAffine(seed, np.float32([[1, 0, dx], [0, 1, dy]]),
                                     (512, 512), borderMode=cv2.BORDER_REFLECT))
    for gamma in (.55, 1.8):
        probes.append(np.rint(255 * (seed / 255.) ** gamma).astype('uint8'))
    codes = np.concatenate([encode([blob(x)])[0].copy() for x in probes])
    del encode
    decode = core.compile_model(decoder, device, cfg)
    for vector in variations(codes):
        yield restored_pixels(decode([blob(seed), vector])[0])
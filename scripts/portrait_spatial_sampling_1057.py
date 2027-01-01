"""Single-frame spatial conditioning ablation for GFPGAN v1.4."""
import cv2
import numpy as np


def gates():
    # First isolate each octave, then attenuate several together.
    yield np.ones(5, np.float32)
    for value in (0., 1.6):
        for j in range(5):
            g = np.ones(5, np.float32)
            g[j] = value
            yield g
    for start in (0, 1, 2, 3, 4):
        g = np.ones(5, np.float32)
        g[start:] = .35
        yield g


def controlled(graph):
    """Fade a spatial affine transformation toward identity, before synthesis."""
    import openvino as ov
    ops = ov.opset13
    params = [ops.parameter([1], np.float32) for _ in range(5)]
    nodes = {n.friendly_name: n for n in graph.get_ordered_ops()}
    sites = []
    for i, gate in enumerate(params):
        for role in ("shift", "scale"):
            name = f"condition_{role}.{i}"
            n = nodes.get(f"/network/{name}/{name}.2/Conv")
            if n is None or list(n.output(0).shape)[-2:] != [8 << i] * 2:
                raise ValueError("incompatible spatial condition graph")
            sites.append((n.output(0), gate, role))
    for x, gate, role in sites:
        consumers = list(x.get_target_inputs())
        one = ops.constant(np.float32(1))
        y = ops.multiply(gate, x)
        if role == "scale":
            y = ops.add(y, ops.subtract(one, gate))
        for port in consumers:
            port.replace_source_output(y.output(0))
    return ov.Model(graph.get_results(), graph.get_parameters() + params)


def runner(path, device="CPU"):
    import openvino as ov
    from restore_portrait_set import restored_pixels
    core = ov.Core()
    graph = controlled(core.read_model(str(path)))
    cfg = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"}
    if device == "CPU":
        cfg["INFERENCE_NUM_THREADS"] = 4
    decode = core.compile_model(graph, device, cfg)
    def run(seed, g):
        blob = cv2.dnn.blobFromImage(seed, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        return restored_pixels(decode([blob, *g.reshape(5, 1)])[0])
    return run


def sample(path, seed, device="CPU"):
    run = runner(path, device)
    for g in gates():
        yield run(seed, g)


def combined(path, observation, device="CPU"):
    from portrait_family_bound_1055 import generate
    run = runner(path, device)
    return np.concatenate([generate(observation, lambda x: run(x, gate))
                           for gate in (np.ones(5, np.float32), np.full(5, .35, np.float32))])
"""Offline experiment: constrain an independent CodeFormer decoder with two token distributions."""
import cv2
import numpy as np


def _split(model):
    import openvino as ov

    nodes = model.get_ordered_ops()
    ports = {name: p for node in nodes for p in node.outputs() for name in p.get_names()}
    names = [f'/blocks.{i}/Add_output_0' for i in (5, 8, 11, 14)] + ['/blocks.24/Conv_output_0']
    top, = [n for n in nodes if n.get_type_name() == 'TopK']
    probs = top.input_value(0)
    if list(probs.shape) != [1, 256, 1024] or not all(name in ports for name in names):
        raise ValueError('Expected the CodeFormer 0.85 export')
    features = [ports[name] for name in names]
    downstream = set(nodes[nodes.index(top)+1:])
    params = []
    for i, port in enumerate([top.output(1), *features]):
        param = ov.opset13.parameter(port.shape, port.get_element_type(), name=f'condition_{i}')
        for edge in list(port.get_target_inputs()):
            if edge.get_node() in downstream:
                edge.replace_source_output(param.output(0))
        params.append(param)
    return (ov.Model([probs, *features], model.get_parameters(), 'encoder'),
            ov.Model([model.output(0)], params, 'decoder'))


def runner(path, device):
    import openvino as ov
    from restore_portrait_set import restored_pixels

    if device not in ('CPU', 'GPU'):
        raise ValueError('Expected GPU or CPU')
    core = ov.Core()
    config = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32')
    enc, dec = [core.compile_model(part, device, config)
                for part in _split(core.read_model(str(path)))]
    encoder, decoder = enc.create_infer_request(), dec.create_infer_request()
    dtype = dec.input(0).get_element_type().to_dtype()

    def encode(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError('Expected 512px BGR8')
        tensor = cv2.dnn.blobFromImage(pic, 1/127.5, mean=(127.5,)*3, swapRB=True)
        outputs = encoder.infer([tensor], share_inputs=True, share_outputs=False)
        return tuple(outputs[k] for k in enc.outputs)

    def decode(indices, features):
        tokens = np.asarray(indices, dtype=dtype).reshape(1, 256, 1)
        out = decoder.infer([tokens, *features], share_inputs=True, share_outputs=True)
        return restored_pixels(out[dec.output(0)])

    return encode, decode, [m.get_property('EXECUTION_DEVICES') for m in (enc, dec)]


def modes(p, q):
    """Only consider codes within a factor of four of the most likely input code."""
    for dist in (p, q):
        if (dist.ndim != 3 or dist.shape[:2] != (1, 256) or dist.shape != p.shape
                or not np.isfinite(dist).all() or np.any(dist < 0)
                or not np.allclose(dist.sum(axis=-1), 1, atol=1e-4)):
            raise ValueError('Expected two normalized 16x16 token distributions')
    logp, logq = (np.log(np.maximum(v, 1e-20)) for v in (p, q))
    valid = logp >= logp.max(axis=-1, keepdims=True) - np.log(4.)
    # One coherent direction per image. Clip the influence of the other prior
    # so that extremely unlikely codes in that model cannot dominate by division.
    delta = np.clip(logq-logp, -2., 2.)
    yield p.argmax(axis=-1)
    for direction in (1., -1.):
        yield np.where(valid, logp + direction * .75 * delta, -np.inf).argmax(axis=-1)


def render(raw, preview, center, encode, decode):
    import portrait_joint_heads as joint

    camera = joint.BlockMeanCamera(512//joint._side(raw))
    p, *features = encode(preview)
    q = encode(center)[0]
    for indices in modes(p, q):
        pic = decode(indices, features)
        cost = float(np.sqrt(np.mean((camera.forward(pic).astype(np.float32)-raw)**2)))
        yield camera.project_smooth(raw, pic), cost

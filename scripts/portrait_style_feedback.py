"""Offline GFPGAN feedback experiment on a single aligned portrait."""
import cv2
import numpy as np

from restore_portrait_set import restored_pixels


def _graphs(model):
    """Cut the unmodified local 1.4 model at its style and conditioning tensors."""
    import openvino as ov

    names = ['/network/Reshape_1_output_0']
    for k in range(7):
        for kind in ('scale', 'shift'):
            prefix = f'condition_{kind}.{k}'
            names.append(f'/network/{prefix}/{prefix}.2/Conv_output_0')
    tensors = {name: port for node in model.get_ordered_ops()
               for port in node.outputs() for name in port.get_names()}
    if not all(name in tensors for name in names):
        raise ValueError("Unrecognized GFPGAN graph")
    ports = [tensors[name] for name in names]
    expected = [[1, 16, 512]]
    for k, channels in enumerate((256, 256, 256, 256, 128, 64, 32)):
        expected.extend([[1, channels, 8 << k, 8 << k]]*2)
    if any(list(p.shape) != shape for p, shape in zip(ports, expected)):
        raise ValueError("Unexpected feature shapes")
    inputs = []
    for i, port in enumerate(ports):
        param = ov.opset13.parameter(port.shape, np.float32, name=f'feature_{i}')
        port.replace(param.output(0))
        inputs.append(param)
    return (ov.Model(ports, model.get_parameters(), 'encoder'),
            ov.Model([model.output(0)], inputs, 'decoder'))


def split_runner(path, device, *, transform=None):
    import openvino as ov

    if device not in ('GPU', 'CPU'):
        raise ValueError("Expected GPU or CPU")
    core = ov.Core()
    models = _graphs(core.read_model(str(path)))
    if transform is not None:
        transform(models[1])
    config = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32')
    enc, dec = [core.compile_model(model, device, config) for model in models]
    read, write = enc.create_infer_request(), dec.create_infer_request()

    def encode(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected 512px BGR8 input")
        tensor = cv2.dnn.blobFromImage(pic, 1/127.5, mean=(127.5,)*3, swapRB=True)
        # Retain independent features after the next encoding call.
        outputs = read.infer([tensor], share_inputs=True, share_outputs=False)
        return tuple(outputs[key] for key in enc.outputs)

    def decode(features):
        result = write.infer(list(features), share_inputs=True, share_outputs=True)
        return restored_pixels(result[dec.output(0)])

    return encode, decode, [part.get_property('EXECUTION_DEVICES') for part in (enc, dec)]

def _correct(center, repeated, sharp, amount, detail):
    # Style and the 8, 16, 32 and 64 px modulation tensors control the
    # hypothesis. Reuse the finer spatial evidence at 128 through 512 px.
    return tuple(a+amount*(a-b)+detail*(c-b)
                 for a, b, c in zip(center[:9], repeated, sharp))+center[9:]


def _render(raw, predict, encode, decode):
    import portrait_joint_heads as joint

    def preview(x):
        center = next(joint.candidates(x, predict))
        return cv2.resize(center, (512, 512), interpolation=cv2.INTER_CUBIC)

    camera = joint.BlockMeanCamera(512//joint._side(raw))
    origin = encode(preview(raw))
    primary = decode(origin)
    low = camera.forward(primary)
    yield primary
    if np.array_equal(low, raw):
        return
    # Feedback is computed BEFORE projection. After projection there would
    # be no residual, even for an incorrect face.
    repeated = encode(preview(low))[:9]
    sharp = encode(primary)[:9]
    # Add back the feature change lost on degradation of this very prediction.
    yield decode(_correct(origin, repeated, sharp, 1., .6))
    # Extrapolate just the data residual to explore a second facial structure.
    yield decode(_correct(origin, repeated, sharp, 3.6, 0.))


def generate(raw, predict, encode, decode):
    """Use the more consistent central estimate and keep distinct alternatives. No reference input."""
    import portrait_joint_heads as joint

    camera = joint.BlockMeanCamera(512//joint._side(raw))
    images = []
    errors = []
    for pic in _render(raw, predict, encode, decode):
        error = camera.forward(pic).astype(np.float32)-raw
        errors.append(float(np.sqrt(np.mean(error**2))))
        output = camera.project_smooth(raw, pic)
        if not camera.contains(raw, output):
            raise ArithmeticError('Feedback result failed replay')
        images.append(output)
    return images, errors, select(images, errors)


def select(images, errors):
    """Do not let exact projection conceal large departures from the observation."""
    import portrait_joint_heads as joint

    if (len(images) not in (1, 3) or len(errors) != len(images)
            or not all(np.isfinite(e) and e >= 0 for e in errors)):
        raise ValueError("Expected one or three predictions and their finite RMSEs")
    small = [cv2.resize(v, (128, 128), interpolation=cv2.INTER_AREA) for v in images]
    order = list(range(len(images)))
    if len(order) > 1 and errors[1] < errors[0]:
        order[0], order[1] = 1, 0
    # Allow at most one additional primary residual's worth of squared error.
    limit = 2.*errors[order[0]]**2
    order = [i for i in order if errors[i]**2 <= limit]
    selected = joint.select([small[i] for i in order])
    return tuple(order[i] for i in selected)


def runner(path, *, cpu=False, shapes=False, landmarks=None):
    """Load one copy of the local model. Retry a failed GPU call as a unit."""
    propose = generate
    options = {}
    if shapes:
        import portrait_generator_shapes as generator
        from functools import partial
        propose = partial(generator.generate, landmarks=landmarks)
        options['transform'] = generator.steer
    functions = None
    device = 'CPU' if cpu else 'GPU'

    def run(raw, predict):
        nonlocal functions, device
        while True:
            try:
                if functions is None:
                    functions = split_runner(path, device, **options)
                return (*propose(raw, predict, *functions[:2]), functions[2])
            except RuntimeError:
                if device == 'CPU':
                    raise
                functions = None
                device = 'CPU'

    return run


def screen(raw, previous, proposals):
    """Test on the actual 512px crop. The 32px proxy is not the original."""
    import portrait_regional_light as light
    import portrait_shared_appearance as shared

    def signature(pic):
        return shared.band(pic, (1.4, 7.)), shared.band(pic, (3.5, 11.))

    base, _ = shared._guidance(raw)
    seen = [signature(pic) for pic in previous]
    for key, candidate in proposals:
        pic = light.present(base, light.register(raw, candidate))
        quality = shared.measure(raw, pic)
        if not shared.supported(quality):
            continue
        sig = signature(pic)
        if all(shared.separated(sig, other) for other in seen):
            seen.append(sig)
            yield key, pic, quality


def screen_input(raw):
    from portrait_regional_light import conditions
    return cv2.resize(next(conditions(raw)), (32, 32), interpolation=cv2.INTER_AREA)


def main():
    import argparse
    from pathlib import Path
    import portrait_joint_heads as joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--gfpgan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--screen', action='store_true', help='Use a 512px aligned screen photo')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--shapes', action='store_true',
                        help='Explore local shape changes in the generator after replay correction')
    parser.add_argument('--landmarks', type=Path, help='Use HR-noSA for two-scale opening checks')
    args = parser.parse_args()
    if args.landmarks and not args.shapes:
        parser.error('--landmarks requires --shapes')
    cv2.ipp.setUseIPP(False)
    cv2.setNumThreads(1)
    raw = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), 1)
    observation = screen_input(raw) if args.screen else raw
    joint._side(observation)
    landmarks = None
    if args.landmarks:
        import portrait_opening
        landmarks = portrait_opening.runner(args.landmarks, not args.cpu)
    run = runner(args.gfpgan, cpu=args.cpu, shapes=args.shapes, landmarks=landmarks)
    pics, errors, keep, devices = run(observation, joint.runner(args.model))
    print('Devices', devices, 'pre-projection RMSE', errors)
    rows = [(j, pics[j]) for j in keep]
    if args.screen:
        rows = [(j, pic) for j, pic, _ in screen(raw, [], rows)]
    if not rows:
        raise SystemExit('No proposal supported by this observation')
    args.output.mkdir(parents=True, exist_ok=False)
    for rank, (key, pic) in enumerate(rows):
        ok, buf = cv2.imencode('.png', pic)
        if not ok:
            raise OSError('Encoding failed')
        (args.output/f'candidate-{rank}-branch-{key}.png').write_bytes(buf.tobytes())


if __name__ == '__main__':
    main()
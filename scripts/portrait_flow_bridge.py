"""Inject paired noise and constrain intermediate low frequencies of local PCFlow."""
import cv2
import numpy as np

SHAPE = (1, 16, 64, 64)


def _check(x):
    if x.shape != SHAPE or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected one finite 16-channel float32 latent")


def constrain(state, anchor, level):
    """Retain the anchor's coarse spatial coefficients on a dyadic grid."""
    _check(state)
    _check(anchor)
    if level not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("Expected power-of-two grid size in 1..64")
    side = 64//level
    rel = (state-anchor).reshape(16, level, side, level, side)
    rel -= rel.mean(axis=(2, 4), keepdims=True)
    return anchor+rel.reshape(SHAPE)


def stages(model):
    """Separate encoder, five Euler steps and decoder without changing weights."""
    import openvino as ov
    nodes = {n.friendly_name: n for n in model.get_ordered_ops()}
    cond = nodes['/encoder/layers/layers.14/Conv'].output(0)
    ports = [nodes['initial_noise'].output(0)] + [
        nodes[f'/Add_{i}'].output(0) for i in range(1, 6)]
    if any(tuple(p.shape) != SHAPE for p in [cond, *ports]):
        raise ValueError("Unrecognized PCFlow graph")
    seed = ports[0].get_node().data.copy()
    _check(seed)
    def split(port, name):
        p = ov.opset13.parameter(SHAPE, np.float32, name=name)
        port.replace(p.output(0))
        return p
    condition = split(cond, 'condition')
    inputs = [split(port, f'step_{i}') for i, port in enumerate(ports)]
    encoder = ov.Model([cond], model.get_parameters(), 'encode')
    steps = [ov.Model([p], [inputs[i], condition], f'advance_{i}')
             for i, p in enumerate(ports[1:])]
    decoder = ov.Model([model.output(0)], [inputs[-1]], 'decode')
    return seed, encoder, steps, decoder


def runner(path, device='GPU'):
    import openvino as ov
    core = ov.Core()
    seed, enc, steps, dec = stages(core.read_model(str(path)))
    def compile_stage(m):
        settings = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32')
        if device == 'CPU':
            settings['INFERENCE_NUM_THREADS'] = 4
        compiled = core.compile_model(m, device, settings)
        return lambda *args: compiled(list(args))[0].copy()
    encode = compile_stage(enc)
    advance = [compile_stage(m) for m in steps]
    decode = compile_stage(dec)

    def sample(image, grid=(16, 16, 8, 8, 8), guide=None, unprojected=False):
        if image.dtype != np.uint8 or image.shape != (512, 512, 3) or len(grid) != 5:
            raise ValueError("Expected aligned BGR8 portrait and five projection levels")
        cond = encode(cv2.dnn.blobFromImage(image, 1/127.5, mean=(127.5,)*3, swapRB=True))
        if guide is not None:
            if guide.dtype != np.uint8 or guide.shape != image.shape:
                raise ValueError("Expected aligned BGR8 guide")
            auxiliary = encode(cv2.dnn.blobFromImage(guide, 1/127.5, mean=(127.5,)*3, swapRB=True))
        draw = np.random.default_rng(888).standard_normal(SHAPE, dtype='f')
        center, pos, neg = seed, draw, -draw
        free_a, free_b = draw, -draw
        for index, (step, level) in enumerate(zip(advance, grid)):
            if unprojected:
                free_a, free_b = step(free_a, cond), step(free_b, cond)
            if guide is not None:
                weight = (.9, .8, .6, .35, .15)[index]
                active = weight*auxiliary+(1-weight)*cond
            else:
                active = cond
            center = step(center, active)
            neg = step(neg, active)
            pos = step(pos, active)
            # Keep an independent component at fine scale and share coarse structure.
            pos, neg = (constrain(x, center, level) for x in (pos, neg))
        def picture(z):
            y = decode(z)
            if not np.isfinite(y).all():
                raise ValueError("Invalid decoder output")
            return np.rint((y[0, ::-1].transpose(1, 2, 0)+1)*127.5).clip(0, 255).astype('uint8')
        outputs = [center, pos, neg]
        if unprojected:
            outputs.extend([free_a, free_b])
        return np.stack([picture(x) for x in outputs])
    return sample


def shared_detail(anchor, first, second):
    """Recover fine edges shared across two proposals; attenuate seed artifacts."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (anchor, first, second)):
        raise ValueError("Expected three aligned BGR8 images")

    def blur(x, radius):
        return cv2.GaussianBlur(x, (0, 0), radius)

    def fine(x):
        a = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        return a-blur(a, 2.)

    x, a, b = map(fine, (anchor, first, second))
    average, contrast = .5*(a+b), .5*(a-b)
    reliable = np.clip(2*blur(a*b, 4.)/(blur(a*a+b*b, 4.)+1.), 0, 1)
    # Retain measured structure where the two samples do not agree.
    common = anchor.astype('f') + (reliable*(average-x))[..., None]
    def image(z):
        return np.rint(z).clip(0, 255).astype(np.uint8)
    return [image(common), image(common+contrast[..., None]), image(common-contrast[..., None])]

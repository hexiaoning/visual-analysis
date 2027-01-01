"""Render direction-dependent eye and lip texture on one aligned observation."""
import cv2
import numpy as np

from portrait_motion_modes_1017 import predict, choose, deform


def compile_model(params, device='CPU', size=512):
    import openvino as ov
    from openvino import opset13 as op
    if size < 32 or size % 2:
        raise ValueError("Expected even input size >= 32")
    p = op.parameter([1, 1, size, size], dtype=np.float32)
    f = op.parameter([1, 2, size//2, size//2], dtype=np.float32)
    x = op.space_to_depth(p, 'depth_first', 2)
    y = op.concat([op.concat([x, op.negative(f)], 1), op.concat([x, f], 1)], 0)
    for i, d in enumerate((1, 2, 3, 2, 1)):
        w = op.constant(params[f'{2*i}.weight'])
        b = op.constant(params[f'{2*i}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, w, [1, 1], [d, d], [d, d], [d, d]), b)
        if i < 4:
            y = op.prelu(y, op.constant(np.float32(.15)))
    y = op.depth_to_space(y, 'depth_first', 2)
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == 'CPU':
        config['INFERENCE_NUM_THREADS'] = 2
    return ov.Core().compile_model(ov.Model([y], [p, f]), device, config)


def texture(gray, field, net):
    if (gray.shape != (512, 512) or field.shape != (512, 512, 2)
            or not np.isfinite(field).all() or not np.isfinite(gray).all()):
        raise ValueError('Expected finite 512px luminance and two-channel displacement')
    x = gray.astype('f')
    xx = (x-cv2.blur(x, (15, 15), borderType=cv2.BORDER_CONSTANT))/16.
    small = cv2.resize(field.astype('f'), (256, 256), interpolation=cv2.INTER_AREA)
    f = np.ascontiguousarray((np.clip(small, -12., 12.)/4.).transpose(2, 0, 1))
    logits = net([xx[None, None], f[None]])[0][:, 0]
    return x+56.*np.tanh(logits)


def steering(raw, prior, model):
    basis, features, targets = model
    k = int(predict(raw, features, targets)[:-1].argmax())
    _, fit = choose(raw, prior, basis[k:k+1])
    strength = fit.get('amplitude', 0.)
    b = basis[k]
    scale = np.sqrt(np.mean(b[6:13, 4:12]**2))
    move = b*(strength/max(scale, 1.e-5))
    move *= np.minimum(1., 16./np.maximum(np.linalg.norm(move, axis=2), .01))[..., None]
    return cv2.resize(move, (512, 512)), dict(mode=k, amplitude=strength)


def render(raw, prior, field, net, *, protected=True):
    for image in (raw, prior):
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError('Expected aligned BGR8 crops')
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    predictions = texture(gray, field, net)
    y, x = np.indices(gray.shape, dtype='f')
    eyes = ((x-256.)/164.)**4+((y-235.)/58.)**4
    lips = ((x-256.)/104.)**4+((y-369.)/56.)**4
    weight = np.exp(-.65*np.minimum(eyes, lips))
    if protected:
        # Leave the frame boundary untouched. A translated ear must not reflect back in.
        taper = np.clip(np.minimum.reduce((x, y, 511.-x, 511.-y))/48., 0., 1.)
        field = field*taper[..., None]
    result = []
    for sign, target in zip((1., -1.), predictions):
        # Backward sampling: early endpoint samples the center at +flow.
        image = deform(prior, field*sign)
        base = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
        residual = target-base
        # Retain broad shading and part of the independent decoder texture.
        delta = residual-cv2.GaussianBlur(residual, (0, 0), 8.)
        correction = weight*.8*np.clip(delta, -48., 48.)
        if protected:
            # Modify transitions only when the predicted and decoder edges agree.
            a, b = [cv2.GaussianBlur(z, (0, 0), .9)-cv2.GaussianBlur(z, (0, 0), 4.)
                    for z in (base, target)]
            aa, bb, ab = [cv2.boxFilter(z, -1, (17, 17)) for z in (a*a, b*b, a*b)]
            support = np.clip(ab/np.sqrt((aa+1.)*(bb+1.)), 0., 1.)
            ratio = np.minimum(1., np.sqrt((bb+1.)/(aa+1.)))
            correction *= support*ratio*taper
        result.append(np.clip(np.rint(image.astype('f')+correction[..., None]), 0, 255).astype('uint8'))
    return result



def passes_texture(prior, pic):
    """Check the eye and mouth areas separately for loss of edge contrast."""
    def strength(im):
        y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype('f')
        band = cv2.GaussianBlur(y, (0, 0), 1.)-cv2.GaussianBlur(y, (0, 0), 3.)
        return np.array([np.mean(np.abs(band[a:b, c:d])) for a, b, c, d in
                         ((190, 274, 130, 252), (190, 274, 260, 382), (330, 412, 176, 336))])
    return bool(np.all(strength(pic) >= .9*strength(prior)))


def assemble(raw, prior, center, alternatives, detect):
    """A texture correction replaces the original, never counts as new coverage."""
    from portrait_motion_modes_1017 import retain
    from portrait_echo_1008 import fit
    replay = fit(raw, center)
    use = min(replay['eye'], replay['train']) >= .55 and detect(center) >= .32
    pics = [center if use else prior, *alternatives]
    ids = retain(raw, pics, detect)
    ids = [j for j in ids if j == 0 or passes_texture(pics[0], pics[j])]
    return pics, dict(corrected=bool(use), ids=ids)


def generate(raw, prior, motion_model, net, detect):
    """Use only an observation and its own previous prediction, already aligned."""
    from portrait_camera_979 import screen_route
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(corrected=False, ids=[0], screen=True)
    field, info = steering(clean, prior, motion_model)
    center = render(clean, prior, np.zeros_like(field), net)[0]
    extras = render(clean, prior, field, net) if info['amplitude'] else []
    pics, record = assemble(clean, prior, center, extras, detect)
    return pics, dict(**record, **info)
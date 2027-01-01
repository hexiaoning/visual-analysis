"""Correspondence observations for single-crop correction and paired training."""
import cv2
import numpy as np


def gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('Expected 512px BGR8')
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)


def normalized(pic):
    return cv2.createCLAHE(2., (8, 8)).apply(
        cv2.resize(gray(pic), (256, 256), interpolation=cv2.INTER_AREA))


def teacher(reference, prior):
    """Training and diagnostics only. Backward sample the prior in reference coordinates."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    move = 2.*dis.calc(normalized(reference), normalized(prior), None)
    move *= np.minimum(1., 24./np.maximum(.01, np.linalg.norm(move, axis=2)))[..., None]
    return cv2.resize(move, (64, 64), interpolation=cv2.INTER_AREA)


def observations(raw, prior):
    """Two local cost volumes, relative texture energy, and a coarse flow estimate."""
    x, y = normalized(raw), normalized(prior)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = cv2.resize(dis.calc(x, y, None), (64, 64), interpolation=cv2.INTER_AREA)
    features = list((np.clip(flow, -12., 12.)/4.).transpose(2, 0, 1))
    for size in (256, 128):
        def band(image):
            a = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype('f')
            return cv2.GaussianBlur(a, (0, 0), .8)-cv2.GaussianBlur(a, (0, 0), 4.)

        def avg(a):
            return cv2.resize(cv2.boxFilter(a, -1, (11, 11)), (64, 64),
                              interpolation=cv2.INTER_AREA)

        a, b = band(x), band(y)
        aa = avg(a*a)
        features.extend((np.log1p(aa)/5., np.log1p(avg(b*b))/5.))
        padded = cv2.copyMakeBorder(b, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        for dy in range(0, 9, 2):
            for dx in range(0, 9, 2):
                c = padded[dy:dy+size, dx:dx+size]
                features.append(avg(a*c)/np.sqrt((aa+4.)*(avg(c*c)+4.)))
    return np.stack(features)


def compile_model(params, device='CPU'):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 56, 64, 64], dtype=np.float32)
    y = p
    for j, (pad, dilation) in enumerate(((0, 1), (1, 1), (2, 2), (1, 1))):
        weights = op.constant(params[f'{2*j}.weight'])
        bias = op.constant(params[f'{2*j}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, weights, [1, 1], [pad]*2, [pad]*2, [dilation]*2), bias)
        if j < 3:
            y = op.prelu(y, op.constant(np.float32(.1)))
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == 'CPU':
        config['INFERENCE_NUM_THREADS'] = 2
    return ov.Core().compile_model(ov.Model([y], [p]), device, config)


def fields(logits):
    if logits.shape != (4, 64, 64) or not np.isfinite(logits).all():
        raise ValueError('Expected finite 4-channel displacement logits')
    y, x = np.indices((512, 512), dtype='f')
    mask = np.clip(np.minimum.reduce([x-64., 448.-x, y-80., 480.-y])/72., 0., 1.)
    common, delta = np.split(12.*np.tanh(logits.astype('f')), 2)
    result = []
    for z in [common, common-delta, common+delta]:
        flow = cv2.resize(z.transpose(1, 2, 0), (512, 512), interpolation=cv2.INTER_CUBIC)
        flow = cv2.GaussianBlur(flow, (0, 0), 3.)*mask[..., None]
        # Bound the deformation gradient to avoid local inversions.
        slope = np.hypot(*[np.linalg.norm(np.diff(flow, axis=k), axis=2).max() for k in (0, 1)])
        result.append(flow*min(1., .85/max(float(slope), .001)))
    return result


def generate(raw, prior, net, detect):
    from portrait_camera_979 import screen_route
    from portrait_echo_1008 import fit
    from portrait_motion_modes_1017 import deform
    from portrait_retain_anchor import distinct_views
    from portrait_texture_1018 import passes_texture
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(ids=[0], screen=True)
    output = net([observations(clean, prior)[None]])[0][0]
    moves = fields(output)
    pics = [prior]+[deform(prior, move) for move in moves]
    records = [fit(clean, p) for p in pics]
    distinct = distinct_views(pics, clean)
    ids = [0]
    for j in (1, 2, 3):
        r = records[j]
        if (min(r['train'], r['eye']) < .55 or not passes_texture(prior, pics[j])
                or detect(pics[j]) < .32):
            continue
        if all(distinct(i, j) for i in ids):
            ids.append(j)
        elif j == 1 and r['eye'] > records[0]['eye'] and r['train'] >= records[0]['train']:
            ids = [1]
    return pics, dict(ids=ids, screen=False, eye=[r['eye'] for r in records],
                      rms=[float(np.sqrt((f[192:416, 128:384]**2).mean())) for f in moves])


def refine(raw, images, ids, net, detect):
    """Retain existing pairs, correct single proposals, preserve abstentions."""
    from portrait_aligned_novelty_1020 import prune
    if len(ids) > 1 and (len(set(ids)) != len(ids) or any(j < 0 or j >= len(images) for j in ids)):
        raise ValueError("Invalid candidate set")
    if not ids:
        return [], dict(ids=[])
    if len(ids) == 1:
        if not 0 <= ids[0] < len(images):
            raise ValueError("Invalid prior index")
        pics, record = generate(raw, images[ids[0]], net, detect)
    else:
        pics = [images[j] for j in ids]
        record = dict(ids=list(range(len(pics))))
    return pics, dict(record, ids=prune(pics, record['ids']))


def infer_crop(raw, models, predict, landmark_net, detect, detector_net, net):
    """Single-observation research entry. Only return the indexed proposals to viewers."""
    from portrait_single_frame_1015 import infer_crop as infer_prior
    images, selection = infer_prior(raw, models, predict, landmark_net, detect, detector_net)
    return refine(raw, images, selection['ids'], net, detect)
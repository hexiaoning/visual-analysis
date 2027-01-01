"""Three joint exposure predictions from one observation and a derived face prior."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route
from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views
from portrait_aligned_novelty_1020 import prune


def compile_model(params, device='CPU', size=512):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 2, size, size], dtype=np.float32)
    x = op.space_to_depth(p, 'depth_first', 2)
    for j, d in enumerate((1, 2, 3, 2, 1)):
        w = op.constant(params[f'{2*j}.weight'])
        b = op.constant(params[f'{2*j}.bias'].reshape(1, -1, 1, 1))
        x = op.add(op.convolution(x, w, [1, 1], [d]*2, [d]*2, [d]*2), b)
        if j < 4:
            x = op.prelu(x, op.constant(np.float32(.15)))
    y = op.depth_to_space(x, 'depth_first', 2)
    options = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == 'CPU':
        options['INFERENCE_NUM_THREADS'] = 2
    return ov.Core().compile_model(ov.Model([y], [p]), device, options)


def predict(pair, net):
    if pair.ndim != 3 or pair.shape[0] != 2 or not np.isfinite(pair).all():
        raise ValueError('Expected a pair of finite luminance images')
    z = pair.astype('f')
    low = np.stack([cv2.blur(x, (15, 15), borderType=cv2.BORDER_CONSTANT) for x in z])
    logits = net([((z-low)/16.)[None]])[0][0]
    return z[:1]+48.*np.tanh(logits)


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def fuse(fine, coarse):
    """Use a single order across all regions, matching by the signed frame difference."""
    if fine.shape != (3, 512, 512) or coarse.shape != (3, 256, 256):
        raise ValueError('Invalid shutter banks')
    wide = np.stack([cv2.resize(x, (512, 512), interpolation=cv2.INTER_CUBIC) for x in coarse])
    a, b = [x[0]-x[2] for x in (fine, wide)]
    if ((a-smooth(a, 10.))*(b-smooth(b, 10.)))[180:420, 120:392].sum() < 0:
        wide = wide[::-1]
    return np.stack([x+smooth(y-x, 2.) for x, y in zip(fine, wide)])


def render(raw, prior, models):
    for x in (raw, prior):
        if x.shape != (512, 512, 3) or x.dtype != np.uint8:
            raise ValueError('Expected 512px BGR8 input and prediction')
    pair = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (raw, prior)])
    small = np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in pair])
    bank = fuse(predict(pair, models[0]), predict(small, models[1]))
    yy, xx = np.indices(pair.shape[1:], dtype='f')
    mask = np.clip(np.minimum.reduce([xx-64., 448.-xx, yy-80., 480.-yy])/72., 0., 1.)
    # Reconstruct signed transitions while retaining the prior's broad luminance and color.
    pics = []
    for y in bank:
        residual = y-pair[1]
        change = np.clip(residual-smooth(residual, 16.), -60., 60.)
        value = prior.astype('f')+(.85*mask*change)[..., None]
        pics.append(np.clip(np.rint(value), 0, 255).astype('uint8'))
    return pics


def generate(raw, prior, models, detect):
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(ids=[0], screen=True)
    pics = [prior, *render(clean, prior, models)]
    replay = [fit(clean, p) for p in pics]
    edge = [float(edge_strength(p)) for p in pics]
    scores = [float(detect(p)) for p in pics]
    eligible = [scores[j] >= .32 and edge[j] >= .9*edge[0] and
                min(r['eye'], r['train']) >= .55 for j, r in enumerate(replay)]
    distinct = distinct_views(pics, clean)
    kept = [0]
    for j in (2, 1, 3):
        if eligible[j] and all(distinct(i, j) for i in kept):
            kept.append(j)
    return pics, dict(ids=prune(pics, kept), pre=kept, eligible=eligible, edge=edge,
                      eye=[r['eye'] for r in replay], detect=scores)

def decode_alternative(raw, prior, proposals, decoder, detect):
    """Regenerate a sharp alternative using the most input-consistent endpoint."""
    from portrait_ridge_1013 import variants
    from portrait_texture_1018 import passes_texture
    if len(proposals) != 3:
        raise ValueError('Expected three joint exposure predictions')
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(ids=[0], screen=True)
    replay = [fit(clean, x) for x in proposals]
    j = max((0, 2), key=lambda i: replay[i]['eye']*replay[i]['train'])
    source = proposals[j]
    fresh = cv2.flip(decoder(cv2.flip(source, 1)), 1)
    alternative = variants(clean, fresh)[2]
    pics = [prior, alternative]
    q = fit(clean, alternative)
    edge = float(edge_strength(alternative))
    detection = float(detect(alternative))
    eligible = detection >= .32 and min(q['train'], q['eye']) >= .55 and passes_texture(prior, alternative)
    pre = [0, 1] if eligible and distinct_views(pics, clean)(0, 1) else [0]
    return pics, dict(ids=prune(pics, pre), pre=pre, picked=j, eye=q['eye'], edge=edge,
                      detection=detection, eligible=bool(eligible))

def prefer_center(raw, pics, record):
    """Use a supported center as the representative of near-identical outputs."""
    if record.get('screen') or record.get('previous_pair'):
        return record
    if len(pics) != 4 or len(record['eligible']) != 4:
        raise ValueError("Expected the prior and three shutter estimates")
    eligible = record['eligible']
    first = 2 if eligible[2] else 0
    different = distinct_views(pics, raw)
    kept = [first]
    for j in (0, 1, 3):
        if j != first and eligible[j] and all(different(i, j) for i in kept):
            kept.append(j)
    return dict(record, ids=prune(pics, kept))

def restore_edges(center, prior):
    """Transport fine structure from the aligned prior where transition signs agree."""
    from portrait_register_1019 import correct
    aligned = correct(center, prior)
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (center, aligned)]
    u, v = [smooth(x, 1.)-smooth(x, 5.) for x in (a, b)]
    power, other, cross = [cv2.boxFilter(x, -1, (17, 17)) for x in (u*u, v*v, u*v)]
    support = np.clip(cross/np.sqrt((power+1.)*(other+1.)), 0., 1.)
    delta = (b-smooth(b, 3.))-(a-smooth(a, 3.))
    y, x = np.indices(a.shape, dtype='f')
    mask = np.clip(np.minimum.reduce([x-64., 448.-x, y-80., 480.-y])/72., 0., 1.)
    change = mask*support*np.clip(delta, -36., 36.)
    return np.clip(np.rint(center.astype('f')+change[..., None]), 0, 255).astype('uint8')

def infer_crop(raw, models, predict_prior, landmark_net, detect, detector_net, nets):
    """Research entry for one aligned crop. Display only the indexed candidates."""
    from portrait_single_frame_1015 import infer_crop as infer_prior
    images, selection = infer_prior(raw, models, predict_prior, landmark_net, detect, detector_net)
    ids = selection['ids']
    if len(set(ids)) != len(ids) or any(j < 0 or j >= len(images) for j in ids):
        raise ValueError("Invalid prior indices")
    if len(ids) != 1:
        return [images[j] for j in ids], dict(ids=list(range(len(ids))), previous_pair=len(ids)>1)
    pics, record = generate(raw, images[ids[0]], nets, detect)
    return pics, prefer_center(raw, pics, record)

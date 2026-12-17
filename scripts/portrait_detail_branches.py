"""Recursive subpixel restoration for an aligned, area-sampled portrait."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera
from portrait_shutter_detail import different


def _apply(image, run, channel):
    n = len(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low = gray[None, None]/np.float32(255)
    out = run(low, np.full_like(low, np.log2(n/64.)*.15))
    if (not isinstance(out, np.ndarray) or out.dtype != np.float32 or
            out.shape != (1, 4, 2*n, 2*n) or not np.isfinite(out).all()):
        raise ValueError("Expected four finite subpixel branches")
    high = cv2.resize(image, (2*n, 2*n), interpolation=cv2.INTER_CUBIC)
    base = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)
    light = out[0, channel]*255.
    return np.clip(high+(light-base)[..., None], 0., 255.)


def restore(raw, run, channel=0):
    """Follow one consistent branch across scales and enforce the camera."""
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or
            raw.shape not in [(n, n, 3) for n in (32, 64, 128, 256)]):
        raise ValueError("Expected square BGR8 area samples at 32, 64, 128 or 256 pixels")
    if type(channel) is not int or channel not in range(4):
        raise ValueError("Unknown detail branch")
    x = raw.astype('f')
    while len(x) < 512:
        x = _apply(x, run, channel)
    draft = np.uint8(np.rint(x))
    camera = BlockMeanCamera(512//len(raw))
    return camera.project_smooth(raw, draft)


def select(pics):
    """Keep the central prediction unless a genuinely different view is supported."""
    if not 1 <= len(pics) <= 4:
        raise ValueError('Expected one to four estimates')
    chosen = [0]
    for i in range(1, len(pics)):
        if all(different(pics[j], pics[i]) and different(pics[i], pics[j]) for j in chosen):
            chosen.append(i)
    return chosen


def blur(field, s):
    return cv2.GaussianBlur(field, (0, 0), s)


def recover(raw, guide, decoded):
    if (raw.dtype != np.uint8 or raw.shape not in ((32, 32, 3), (64, 64, 3))
            or any(x.dtype != np.uint8 or x.shape != (512, 512, 3) for x in (guide, decoded))):
        raise ValueError('Expected area samples and two aligned 512px images')
    c = BlockMeanCamera(512//len(raw))
    if not c.contains(raw, guide) or not c.contains(raw, decoded):
        raise ValueError('Unsupported guide or decoded image')
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (guide, decoded)]
    # Use measured structure at the input resolution to limit added texture.
    scale = 512./len(raw)
    ga, gb = [blur(x, scale*.18)-blur(x, scale*.65) for x in (a, b)]
    def local(x):
        return blur(x, scale*.64)
    agreement = local(ga*gb)/np.sqrt((local(ga*ga)+2.)*(local(gb*gb)+2.))
    amount = np.clip((agreement-.36)*1.6, .16, .96)
    # With a stronger observation, defer to its contours at finer scales.
    residual = b-a
    change = amount*(residual-blur(residual, .28*scale))
    draft = np.uint8(np.clip(np.rint(guide.astype('f')+change[..., None]), 0., 255.))
    return c.project_smooth(raw, draft)


def predict(raw, run, decode):
    """Decode one or two guides, checking support before returning alternatives.

    run is the local twofold model and decode is a local image-to-image
    restorer. The caller is responsible for the aligned area camera assumption.
    """
    from portrait_texture_alignment import descriptors

    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or
            raw.shape not in ((32, 32, 3), (64, 64, 3))):
        raise ValueError('Expected a 32px or 64px aligned area observation')
    camera = BlockMeanCamera(512//len(raw))
    guide = restore(raw, run)
    drafts = [decode(guide.copy())]
    if len(raw) == 32:
        mirror = cv2.flip(restore(raw, run, 2), 1)
        drafts.append(decode(mirror))
    if any(not isinstance(pic, np.ndarray) or pic.dtype != np.uint8
           or pic.shape != guide.shape for pic in drafts):
        raise ValueError('Expected a BGR8 512px decoder result')
    if len(drafts) == 2:
        drafts[1] = cv2.flip(drafts[1], 1)
    costs = [float(np.sqrt(np.mean((camera.forward(p).astype('f')-raw)**2))) for p in drafts]
    pics = [recover(raw, guide, camera.project_smooth(raw, p)) for p in drafts]
    if not all(camera.contains(raw, p) for p in pics):
        raise ArithmeticError('Independent replay failed')
    levels = [float(descriptors(p)[4].std()) for p in pics]
    keep = [0]
    if len(pics) == 2 and min(levels) >= .8*max(levels) and max(costs) <= np.sqrt(2)*min(costs):
        keep = select(pics)
    return [(i, pics[i], costs[i]) for i in keep]


def local_runner(model_path):
    """Reuse an offline OpenVINO CPU request at each resolution, one caller at a time."""
    from pathlib import Path

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    import openvino as ov

    core = ov.Core()
    requests = {}
    config = dict(INFERENCE_PRECISION_HINT='f32', PERFORMANCE_HINT='LATENCY',
                  PERF_COUNT='YES', INFERENCE_NUM_THREADS=2)

    def run(luma, level):
        if (luma.shape not in [(1, 1, n, n) for n in (32, 64, 128, 256)]
                or luma.shape != level.shape):
            raise ValueError('Invalid input tensor shapes')
        size = luma.shape[-1]
        if size not in requests:
            net = core.read_model(str(path))
            net.reshape({'luma': list(luma.shape), 'level': list(level.shape)})
            requests[size] = core.compile_model(net, 'CPU', config).create_infer_request()
        req = requests[size]
        req.infer({'luma': luma, 'level': level})
        return req.get_output_tensor(0).data.copy()

    return run


def _screen_guides(p, run):
    """Generate conditioned inputs without consulting other captures."""
    import portrait_glare_hypotheses as glare
    red = dict(glare.diffuse_guides(p))
    if 'matte' in red:
        guides = {'matte': red['matte'], 'shadow': glare.shadow_guide(p)}
    else:
        guides = {tag: pic for tag, pic in glare.guides(p) if tag in ('balanced', 'mirror')}
        guides.update(glare.highlights(p))
    for tag, guide in guides.items():
        for size in (64, 32):
            samples = BlockMeanCamera(512//size).forward(guide)
            yield tag, size, restore(samples, run)


def select_screen(pool, infer):
    """Require structure, replay and an eye or mouth difference for a second view."""
    import portrait_glare_hypotheses as glare

    def rank(row):
        q = row[2]
        return q['correlation']*q['mean']*min(q['detail'], 4.5)

    order = sorted([row for row in pool if glare.plausible(row[2])], key=rank, reverse=True)
    keep = []
    for row in order:
        if not keep:
            keep.append(row)
        else:
            event = glare.distinct(keep[0][1], row[1], infer)
            if event:
                key, image, scores, replay = row
                keep.append((key, image, dict(scores, difference=event), replay))
                break
    return keep


def screen_predict(raw, run, decode, infer):
    """Screen-photo variant. The full crop is checked by approximate replay only."""
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check

    _check(raw)
    p = glare.degrid(raw)
    pool = []
    for tag, size, guide in _screen_guides(p, run):
        draft = decode(guide)
        _check(draft)
        if tag == 'mirror' or tag.endswith('_flip'):
            draft = cv2.flip(draft, 1)
        render = glare.shadow_render if tag == 'shadow' else glare.decorate
        pic = render(p, draft)
        scores, replay = glare.score(p, pic)
        pool.append((tag+str(size), pic, scores, replay))
    return select_screen(pool, infer)

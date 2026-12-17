"""Sample subpixel luminance differences conditioned on a single area observation."""
import cv2
import numpy as np

from portrait_detail_branches import _apply, restore
from portrait_shutter_detail import different
from portrait_texture_alignment import descriptors
from portrait_preimage import BlockMeanCamera


def _condition(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)/np.float32(255.)
    n = len(gray)

    def avg(p):
        return cv2.blur(p, (3, 3), borderType=cv2.BORDER_REPLICATE)

    contrast = np.sqrt(avg((gray-avg(gray))**2)+.00014)
    pad = np.pad(gray, 1, mode='edge')
    fields = [(pad[i:i+n, j:j+n]-gray)/contrast for i in range(3) for j in range(3)
              if (i, j) != (1, 1)]
    return np.stack([np.clip(p, -6., 6.) for p in fields]+[
        contrast*3., np.full_like(gray, np.log2(n/64.)*.15)]), contrast*255.


def _synthesize(image, contrast, state):
    # Inverse transform omits the constant component of each 2x2 block.
    x, y, z = state * (contrast*.25)
    z = z*.54
    high = cv2.resize(image, (2*len(image),)*2, interpolation=cv2.INTER_CUBIC)
    base = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)
    avg = cv2.resize(base, image.shape[:2], interpolation=cv2.INTER_AREA)
    mean = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)-avg
    detail = np.empty_like(base)
    detail[0::2, 0::2] = mean+x+y+z
    detail[0::2, 1::2] = mean-x+y-z
    detail[1::2, 0::2] = mean+x-y-z
    detail[1::2, 1::2] = mean-x-y+z
    return np.clip(high+detail[..., None], 0., 255.)


def _expand(image, velocity, noise, steps):
    fields, contrast = _condition(image)
    state = noise
    step = np.pi/(2*steps)
    cs, sn = np.float32(np.cos(step)), np.float32(np.sin(step))
    args = np.empty((1, 12, *contrast.shape), np.float32)
    args[0, :10] = fields
    for i in range(steps, 0, -1):
        args[0, 10] = np.cos(step*i)
        args[0, 11] = np.sin(step*i)
        v = velocity(args, state[None])
        if (not isinstance(v, np.ndarray) or v.shape != (1, *state.shape)
                or v.dtype != np.float32 or not np.isfinite(v).all()):
            raise ValueError("Invalid predicted subpixel velocity")
        state = cs*state-sn*v[0]
    return _synthesize(image, contrast, state.clip(-5., 5.))


def sample(raw, velocity, detail, seed, *, sign=1, steps=8, until=128, temperature=1.):
    """Generate a single complete hypothesis. The seed is not a likelihood."""
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or
            raw.shape not in ((32, 32, 3), (64, 64, 3))):
        raise ValueError("Expected a 32px or 64px BGR8 observation")
    if (not isinstance(steps, int) or not 2 <= steps <= 64 or sign not in (-1, 1)
            or until not in (128, 256) or not 0. <= temperature <= 2.):
        raise ValueError("Unsupported sampling configuration")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Expected a non-negative integer seed')
    rng = np.random.default_rng(seed)
    p = raw.astype(np.float32)
    while len(p) < until:
        noise = rng.standard_normal((3, len(p), len(p)), dtype=np.float32)
        p = _expand(p, velocity, noise*np.float32(sign*temperature), steps)
    while len(p) < 512:
        p = _apply(p, detail, 0)
    camera = BlockMeanCamera(512//len(raw))
    result = camera.project_smooth(raw, np.uint8(np.rint(p)))
    if not camera.contains(raw, result):
        raise ArithmeticError("Candidate does not reproduce input")
    return result


def _guides(raw, velocity, detail):
    yield restore(raw, detail)
    for sign in (1, -1):
        yield sample(raw, velocity, detail, 8, sign=sign, temperature=.90)


def _accept(images, costs):
    """Require replay before projection, plausible texture and distinct final views."""
    if (len(images) != 3 or len(costs) != 3 or
            any(not np.isfinite(c) or c < 0 for c in costs)):
        raise ValueError("Expected three views with finite replay costs")
    levels = [float(descriptors(q)[4].std()) for q in images]
    keep = [0]
    for j in sorted((1, 2), key=lambda k: costs[k]):
        if (costs[j]**2 > 2.*costs[0]**2 or
                not .8*levels[0] <= levels[j] <= 1.30*levels[0]):
            continue
        if all(different(images[i], images[j]) and different(images[j], images[i])
               for i in keep):
            keep.append(j)
    return keep


def predict(raw, velocity, detail, decode):
    """Return (index, BGR8 portrait, pre-projection RMS error) for each retained view.

    Use one aligned 32px or 64px mean-sampled face. Neither a noisy guide
    nor a pair average qualifies as a finished restoration.
    """
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or
            raw.shape not in ((32, 32, 3), (64, 64, 3))):
        raise ValueError("Expected a 32px or 64px BGR8 observation")
    camera = BlockMeanCamera(512//len(raw))
    images, costs = [], []
    for guide in _guides(raw, velocity, detail):
        draft = decode(guide)
        if (not isinstance(draft, np.ndarray) or draft.dtype != np.uint8
                or draft.shape != (512, 512, 3)):
            raise ValueError("Expected 512px BGR8 portrait decoder output")
        delta = camera.forward(draft).astype('f')-raw
        costs.append(float(np.sqrt(np.mean(delta**2))))
        image = camera.project_smooth(raw, draft)
        if not camera.contains(raw, image):
            raise ArithmeticError("Finished portrait failed replay")
        images.append(image)
    return [(i, images[i], costs[i]) for i in _accept(images, costs)]


def local_runner(path, device='CPU'):
    """Compile only the required scales of a local velocity model on first use."""
    from pathlib import Path

    if not Path(path).is_file():
        raise FileNotFoundError(path)
    if device not in ('CPU', 'GPU'):
        raise ValueError("Expected CPU or GPU")
    import openvino as ov

    core = ov.Core()
    cfg = dict(INFERENCE_PRECISION_HINT='f32', PERFORMANCE_HINT='LATENCY', PERF_COUNT='YES')
    if device == 'CPU':
        cfg['INFERENCE_NUM_THREADS'] = 2
    requests = {}

    def run(condition, state):
        n = state.shape[-1]
        if (n not in (32, 64, 128) or state.shape != (1, 3, n, n)
                or condition.shape != (1, 12, n, n)):
            raise ValueError("Incompatible state and conditioning data")
        if n not in requests:
            net = core.read_model(str(path))
            net.reshape({'condition': list(condition.shape), 'state': list(state.shape)})
            requests[n] = core.compile_model(net, device, cfg).create_infer_request()
        req = requests[n]
        req.infer({'condition': condition, 'state': state})
        return req.get_output_tensor(0).data.copy()

    return run


def screen_predict(raw, velocity, detail, decode, infer):
    """Supplement a screen restoration only if every existing view is distinct.

    The 32px observation is made from the selected exposure guide. It is
    internal to the decoder. Check output against the full capture separately.
    """
    import portrait_detail_branches as branches
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check

    _check(raw)
    selected = branches.screen_predict(raw, detail, decode, infer)
    if not selected:
        return []
    p = glare.degrid(raw)
    red = dict(glare.diffuse_guides(p))
    if 'matte' in red:
        inputs = {'matte': red['matte'], 'shadow': glare.shadow_guide(p)}
    else:
        inputs = dict(glare.guides(p))
        inputs.update(glare.highlights(p))
    variants = []
    tags = dict.fromkeys(row[0][:-2] for row in selected)
    for tag in tags:
        x = BlockMeanCamera(16).forward(inputs[tag])
        for sign in (1, -1):
            guide = sample(x, velocity, detail, 8, sign=sign, temperature=.90)
            draft = decode(guide)
            _check(draft)
            if tag == 'mirror' or tag.endswith('_flip'):
                draft = cv2.flip(draft, 1)
            render = glare.shadow_render if tag == 'shadow' else glare.decorate
            pic = render(p, draft)
            q, replay = glare.score(p, pic)
            if glare.plausible(q):
                variants.append((f'{tag}-sample{sign:+}', pic, q, replay))
    for key, pic, q, replay in sorted(variants, key=lambda v: v[2]['correlation']*v[2]['mean'],
                                     reverse=True):
        events = [glare.distinct(earlier[1], pic, infer) for earlier in selected]
        if all(events):
            selected.append((key, pic, dict(q, differences=events), replay))
    return selected

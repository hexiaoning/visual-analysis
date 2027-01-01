"""Balance different single-image generators by local phase and contrast."""
import cv2
import numpy as np

from portrait_aligned_novelty_1020 import distinct
from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_part_assignment_1025 import unsupported_texture
from portrait_retain_anchor import distinct_views


def _gray(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8 image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')


def _avg(x):
    return cv2.boxFilter(x, -1, (35, 35))


def _blur(x, radius):
    return cv2.GaussianBlur(x, (0, 0), radius)


def representatives(bank):
    """Each family gets one vote regardless of its number of samples."""
    names = ('native', 'scale', 'guide', 'middle', 'prior', 'gan')
    if not {'native', 'scale', 'gan'}.issubset(bank):
        raise ValueError("Missing sensor or generator predictions")
    base = [bank[key] for key in names if key in bank]
    for prefix in ('slot', 'gan'):
        values = [p for k, p in bank.items() if k.startswith(prefix) and k != prefix]
        if values:
            base.append(np.median(np.stack(values), axis=0).astype('uint8'))
    return base


def synthesize(raw, bank):
    """Mix measured edges and supported generated detail using local energy."""
    base = representatives(bank)
    anchor = bank.get('prior', bank['gan'])
    observed = _gray(raw)
    gray = [_gray(t) for t in base]
    ref = _gray(anchor)
    y, x = np.indices(ref.shape, dtype='f')
    taper = np.clip(np.minimum.reduce((x-60., 452.-x, y-108., 473.-y))/56., 0., 1.)
    delta = np.zeros((3, 512, 512), 'f')
    for sigma in (1., 2.5, 6., 13.):
        images = [ref, observed, *gray]
        smooth = [_blur(z, sigma) for z in images]
        g, obs, *bands = [z-lo for z, lo in zip(images, smooth)]
        ref, observed, *gray = smooth
        energy = np.stack([_avg(t*t) for t in bands])
        scaled = np.stack(bands)/np.sqrt(energy+.35)
        # Preserve the direction of the native branch even when generative
        # models agree with each other on a different detail.
        native = scaled[:2].mean(0)
        generated = scaled[2:].mean(0)
        sensor = obs/np.sqrt(_avg(obs*obs)+.35)
        gain = np.sqrt(_avg(g*g)+.35)
        support = np.clip(_avg(native*sensor), 0., 1.)
        target = np.minimum(gain, 2.*np.sqrt(energy[:2].mean(0)+.35))
        for j, fraction in enumerate((.15, .55, .90)):
            weight = np.clip(fraction+.25*(support-.5), .05, .95)
            direction = weight*native+(1.-weight)*generated
            amp = np.sqrt(_avg(direction**2)+.08)
            correction = direction/amp*target-g
            delta[j] += np.clip(correction, -32., 32.)
    return [np.clip(np.rint(anchor.astype('f')+(taper*d)[..., None]), 0, 255).astype('uint8')
            for d in delta]



def local_detail(pic):
    """Compare eyes, nose and mouth separately so sharp hair cannot mask a blurred eye."""
    y = _gray(pic)
    high = y-_blur(y, 1.6)
    return np.array([high[v-34:v+34, u-45:u+45].std() for u, v in
                     ((192, 236), (320, 236), (256, 306), (256, 372))])


def detail_guard(strength, prior):
    return bool(np.all(strength >= .6*prior))


def select(raw, bank, detect):
    """Only return indices of plausible, mutually distinct candidates."""
    mixed = synthesize(raw, bank)
    anchor = bank.get('prior', bank['gan'])
    pics = [*mixed, anchor, bank['native'], bank['gan']]
    if 'guide' in bank:
        pics.append(bank['guide'])
    quality = [float(edge_strength(p)) for p in pics]
    check = [fit(raw, p) for p in pics]
    texture = [unsupported_texture(anchor, p) for p in pics]
    detail = [local_detail(p) for p in pics]
    eligible = [j for j, r in enumerate(check) if min(r['eye'], r['train']) >= .55
                and detail_guard(detail[j], detail[3]) and texture[j] <= 1. and quality[j] >= .75*quality[3]]
    # Reward agreement with both input and other estimators, without rewarding
    # a repeated image from the same family.
    med = representatives(bank)
    def signature(pic):
        a = _gray(pic)[176:422, 120:392]
        x = _blur(a, 1.6)-_blur(a, 6.)
        return x/max(float(np.linalg.norm(x)), 1.e-6)
    center = np.mean([signature(p) for p in med], 0)
    votes = [float((signature(p)*center).sum()) for p in pics]
    score = [votes[j]+.5*min(r['eye'], r['train']) for j, r in enumerate(check)]
    diff = distinct_views(pics, raw)
    ids = []
    for j in sorted(eligible, key=score.__getitem__, reverse=True):
        if all(diff(i, j) and distinct(pics[i], pics[j]) for i in ids) and detect(pics[j]) >= .32:
            ids.append(j)
    return pics, dict(ids=ids, edge=quality, texture=texture, eligible=eligible,
                      eye=[r['eye'] for r in check], agreement=votes, detail=[v.tolist() for v in detail])


def infer(raw, generators, detect):
    """Each generator takes only the same aligned observation."""
    return select(raw, {name: fn(raw) for name, fn in generators.items()}, detect)


def extend(raw, bank, pics, record, detect):
    """Consider individual family members after checking the fused representatives."""
    names = [k for k in bank if k == 'middle' or k.startswith('slot')
             or (k.startswith('gan') and k != 'gan')]
    all_pics = list(pics)+[bank[k] for k in names]
    ids = list(record['ids'])
    anchor = pics[3]
    different = distinct_views(all_pics, raw)
    edges = list(record['edge'])
    eyes = list(record['eye'])
    for j in range(len(pics), len(all_pics)):
        p = all_pics[j]
        replay = fit(raw, p)
        edges.append(float(edge_strength(p)))
        eyes.append(replay['eye'])
        if (min(replay['eye'], replay['train']) >= .55 and edges[j] >= .75*edges[3]
                and detail_guard(local_detail(p), local_detail(anchor))
                and unsupported_texture(anchor, p) <= 1.
                and all(different(i, j) and distinct(all_pics[i], p) for i in ids)
                and detect(p) >= .32):
            ids.append(j)
    return all_pics, dict(ids=ids, edge=edges, eye=eyes, extra=names, initial=record)


def infer_extended(raw, generators, detect):
    bank = {name: fn(raw) for name, fn in generators.items()}
    pics, record = select(raw, bank, detect)
    return extend(raw, bank, pics, record, detect)
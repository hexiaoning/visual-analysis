"""Sharp hypotheses with withheld-tile photometric replay on a single screen capture."""
import cv2
import numpy as np

import portrait_grid_views as grid
import portrait_opening as opening
import portrait_shared_appearance as shared
from portrait_screen_hypotheses import blur, _bytes, _check


def degrid(src):
    p = grid.filter_grid(src)
    return cv2.resize(cv2.resize(p, (96, 96), interpolation=cv2.INTER_AREA), (512, 512), interpolation=cv2.INTER_CUBIC)


def guides(p):
    a = shared.luminance(p)
    q = blur(a, 2.)
    avg = blur(q, 32.)
    std = np.sqrt(np.maximum(1., blur((q-avg)**2, 32.)))
    contrast = (q-avg)/np.maximum(std, 14.)
    gentle = _bytes((133.+contrast*26.+.38*(avg-np.median(avg)))[..., None]+.18*(p-a[..., None]))
    yield 'balanced', gentle
    yield 'muted', grid.prepare(p)
    # Use a robust correction for narrow reflected light streaks.
    broad = cv2.medianBlur(_bytes(cv2.resize(q, (64, 64), interpolation=cv2.INTER_AREA)), 5)
    broad = cv2.resize(broad, (512, 512), interpolation=cv2.INTER_CUBIC)
    q = q-np.clip(q-broad-15., 0., 120.)*.95
    shade = blur(q, 21.)
    ratio = (q-shade)/np.maximum(14., shade*.23)
    yield 'diffuse', _bytes((133.+.48*(shade-np.median(shade))+31.*ratio)[..., None]+.10*(p-a[..., None]))
    yield 'mirror', cv2.flip(gentle, 1)


def heldout(gray, projected):
    """Hold tiles out of exposure fitting only. The decoder uses the whole photo."""
    if gray.shape != (64, 64) or projected.shape != gray.shape:
        raise ValueError('Expected two 64x64 luminance maps')
    gray, projected = gray.astype('f'), projected.astype('f')
    # Alternate 32x32 pixel tiles. Estimate local affine exposure from the
    # other parity only, and score the withheld cells once.
    iy, ix = np.indices(gray.shape)
    out = np.empty_like(gray)
    for parity in (0, 1):
        keep = ((ix//4 + iy//4) % 2 == parity)
        mask = np.float32(keep)
        denom = blur(mask, 5.)
        def avg(q):
            return blur(q*mask, 5.)/denom
        a, b = avg(projected), avg(gray)
        cross = avg(projected*gray)-a*b
        var = np.maximum(avg(projected**2)-a*a, 0.)
        slope = np.clip((cross+36.)/(var+36.), .35, 2.4)
        out[~keep] = (b+slope*(projected-a))[~keep]
    return out


def thumb(pic):
    return cv2.resize(shared.luminance(pic), (64, 64), interpolation=cv2.INTER_AREA)


def decorate(raw, pic):
    # Preserve portrait detail, limiting the amount of low-frequency correction.
    z = shared.luminance(pic)
    src = raw.astype('f')
    # Where the uncorrected guide already follows every major contour,
    # retain measured color and local geometry. Use the decoder for the
    # missing high band only. Dark portraits need separate exposure fitting.
    local = shared.agreement(shared.band(raw, (4., 16.)), shared.band(pic, (4., 16.)))
    if min(local.values()) >= .90 and np.median(shared.luminance(raw)[201:400, 138:374]) >= 90.:
        aligned = shared.luminance(shared.register(raw, pic))
        original = shared.luminance(raw)
        high = aligned-blur(aligned, 2.4)
        middle = blur(aligned-original, 2.4)-blur(aligned-original, 8.)
        return _bytes(src+(.83*high+.28*middle)[..., None])
    y = shared.luminance(src)
    color = blur(src-y[..., None], 12.)
    mid = np.median(y[200:400, 140:370])
    weight = np.clip((112.-mid)/60., .0, 1.)
    target = (1.-weight)*y+weight*255.*(y/255.)**.68
    normal = blur(target, 20.)
    center = blur(z, 20.)
    low = .62*normal+.38*center
    return _bytes((low+z-center)[..., None]+.43*color+.35*(pic.astype('f')-z[..., None]))


def score(raw, pic):
    _check(raw)
    _check(pic)
    a = thumb(raw)
    b = thumb(pic)
    region = np.s_[22:51, 16:48]
    replay = []
    for s in (0., .5, 1., 1.5, 2.):
        bp = blur(b, s) if s else b
        projection = heldout(a, bp)
        x, y = a[region], projection[region]
        corr = float(cv2.matchTemplate(x, y, cv2.TM_CCOEFF_NORMED)[0, 0]) if min(x.std(), y.std()) > .5 else 0.
        error = float(np.mean(np.abs(x-y)))
        replay.append((error, s, corr, projection))
    error, s, corr, projection = min(replay, key=lambda r: (r[0], r[1]))
    structural = shared.agreement(shared.band(raw, (4., 16.)), shared.band(pic, (4., 16.)))
    contrast = float(shared.band(pic, (.65, 2.2))[180:399, 134:376].std())
    low = min(structural.values())
    mean = float(np.mean(list(structural.values())))
    record = dict(correlation=corr, error=error, scale=s, detail=contrast, low=low,
                  mean=mean, local=structural)
    return record, _bytes(cv2.cvtColor(cv2.resize(projection, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR))


def diffuse_guides(p):
    b, g, r = [a.astype('f') for a in cv2.split(p)]
    delta = blur(np.maximum(0., r-.5*(b+g)), 3.)
    mask = np.s_[201:400, 138:374]
    norm = np.percentile(delta[mask], 91)
    if np.median(shared.luminance(p)[mask]) >= 90. or norm < 35. or np.median(r[mask]) < 1.35*np.median(g[mask]):
        return
    ratio = np.clip(delta/norm, 0., 1.)
    matte = 45.+145.*np.sqrt(ratio)
    def gray(y):
        return cv2.cvtColor(_bytes(y), cv2.COLOR_GRAY2BGR)
    yield 'matte', gray(matte)
    # Suppress broad bands shared across both eye sockets.
    avg = cv2.GaussianBlur(matte, (0, 0), 44., sigmaY=3.)
    diff = avg-blur(matte, 25.)
    soft = 70.+.62*matte-.50*diff
    yield 'soft', gray(blur(soft, 3.5))
    yield 'soft_flip', gray(blur(soft, 3.5)[:, ::-1])
    z = np.sqrt(blur(r, 5.)/255.)
    yield 'red', gray(36.+z*183.)
    floor = np.minimum(b, g)
    frac = delta/(blur(floor, 4.)+45.)
    yield 'ratio', gray(70.+np.clip(blur(frac, 4.), 0., .9)*127.)


def highlights(p):
    """Allow small, isolated bright regions to be photographed-screen glare."""
    y = shared.luminance(p)
    low = blur(y, 16.)
    roi = np.s_[194:270, 105:407]
    peaks = (y > 195.) & (y-low > 22.)
    if np.sum(peaks[roi]) < 90:
        return
    # Estimate the illumination from surrounding pixels with much lower peak
    # contrast. No mirroring of individual facial regions or external guide.
    threshold = np.clip((y-low-7.)/22., 0., 1.)*np.clip((y-165.)/35., 0., 1.)
    cover = cv2.dilate(threshold, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    cover = blur(cover, 5.)
    base = blur((1.-cover)*y, 23.)/np.maximum(blur(1.-cover, 23.), .05)
    corrected = _bytes(p.astype('f')-(cover*np.maximum(y-base, 0.))[..., None])
    guide = next(guides(corrected))[1]
    yield 'glare', guide
    yield 'glare_flip', cv2.flip(guide, 1)


def plausible(q):
    return (q['correlation'] >= .90 and q['mean'] >= .85 and q['low'] >= .75 and
            1. <= q['detail'] <= 7.5)


def shadow_guide(p):
    """Model a multiplicative shadow on a strongly red, dim capture."""
    _check(p)
    b, g, r = cv2.split(blur(p.astype('f'), 2.8))
    red = np.maximum(0., r-.55*g-.45*b)
    # The floor limits sensitivity to nearly black channel values.
    ratio = np.sqrt(red/(np.minimum(b, g)+16.))
    scale = max(.05, np.percentile(ratio[195:397, 135:376], 95))
    tone = 50.+130.*np.minimum(1.22, ratio/scale)
    return cv2.cvtColor(_bytes(tone), cv2.COLOR_GRAY2BGR)


def shadow_render(p, draft):
    """Restore measured mid-scale contrast and limit unsupported glints."""
    _check(p)
    _check(draft)
    image = decorate(p, draft)
    x = shared.luminance(p)
    y = shared.luminance(image)
    a, b = (blur(q, 3.)-blur(q, 18.) for q in (x, y))
    dark = np.clip((54.-blur(x, 2.))/36., 0., 1.)
    noise = np.maximum(y-blur(y, 3.)-3., 0.)*dark
    gain = np.clip(np.sqrt((blur(b*b, 20.)+55.)/(blur(a*a, 20.)+55.)), .65, 1.2)
    delta = np.clip(.9*(a*gain-b), -32., 32.)-.85*noise
    base = _bytes(image.astype('f')+delta[..., None])
    z = shared.luminance(base)
    deep = np.clip((35.-blur(x, 3.))/29., 0., 1.)
    attenuation = .65*deep*np.maximum(z-75., 0.)
    fine = .30*(z-blur(z, 1.8))
    return _bytes(base.astype('f')+(fine-attenuation)[..., None])


def distinct(a, b, infer):
    from portrait_shutter_detail import different

    if not (different(a, b) and different(b, a)):
        return None
    fine = shared.distance(shared.band(a, (.8, 4.)), shared.band(b, (.8, 4.)))
    return opening.change(opening.measure(a, infer), opening.measure(b, infer), fine)


def supplement(p, current, draft, infer):
    """Only admit a different reading alongside a supported first candidate."""
    pic = shadow_render(p, draft)
    info, replay = score(p, pic)
    if plausible(info):
        change = distinct(current, pic, infer)
        if change:
            info['difference'] = change
            return 'shadow', pic, info, replay
    return None


def choose(p, drafts, infer):
    """Keep at most two. A changed reflection is not evidence of a new face."""
    _check(p)
    scores, images, previews = {}, {}, {}
    for key, draft in drafts.items():
        _check(draft)
        pic = decorate(p, draft)
        info, replay = score(p, pic)
        images[key] = pic
        previews[key] = replay
        scores[key] = info

    def preference(k):
        q = scores[k]
        return q['correlation'] * q['mean'] * min(q['detail'], 4.5)

    pool = [k for k, q in scores.items() if plausible(q)]
    # Suppress candidates that reproduce glare in strongly red captures.
    if 'matte' in scores:
        pool = [k for k in pool if k in ('matte', 'red', 'soft', 'soft_flip', 'ratio')]
    pool.sort(key=preference, reverse=True)
    keep = pool[:1]
    for other in pool[1:]:
        a, b = images[pool[0]], images[other]
        change = distinct(a, b, infer)
        if change:
            scores[other]['difference'] = change
            keep.append(other)
            break
    return keep, images, scores, previews


def stripe_candidate(p, decode):
    """Check both the recovered lighting and a replay with the stripe restored."""
    import portrait_exposure_stripe as stripe

    match = stripe.scan(p)
    if match is None:
        return None
    clean, lighting = match
    draft = decode(next(guides(clean))[1])
    _check(draft)
    image = decorate(clean, draft)
    quality, _ = score(clean, image)
    if not plausible(quality):
        return None
    observed, preview = score(p, stripe.reapply(image, lighting))
    if (observed['correlation'] < .90 or observed['mean'] < .85 or
            observed['low'] < .75):
        return None
    observed.update(lighting=lighting, projected_detail=observed['detail'],
                    detail=quality['detail'], corrected=quality)
    return 'stripe', image, observed, preview


def predict(raw, decode, infer):
    """Use one aligned photo and local GFPGAN and HR-noSA callables."""
    _check(raw)
    p = degrid(raw)
    dark = list(diffuse_guides(p))
    if dark:
        candidate = stripe_candidate(p, decode)
        if candidate is not None:
            return [candidate]
    drafts = {}
    for key, guide in [*guides(p), *dark, *highlights(p)]:
        decoded = decode(guide)
        _check(decoded)
        if key == 'mirror' or key.endswith('_flip'):
            decoded = cv2.flip(decoded, 1)
        drafts[key] = decoded
    names, images, scores, previews = choose(p, drafts, infer)
    results = [(key, images[key], scores[key], previews[key]) for key in names]
    if len(results) == 1 and 'matte' in drafts:
        extra = supplement(p, results[0][1], decode(shadow_guide(p)), infer)
        if extra is not None:
            results.append(extra)
    return results


def run_file(source, target, models, landmarks, *, cpu=False):
    """Offline evaluation entry point. Write a new directory, never edit a source."""
    import json
    import portrait_full_alignment as alignment
    import portrait_shutter_recovery as recovery
    import restore_portrait_set as restore

    if target.exists():
        raise FileExistsError(target)
    image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Could not decode input')
    raw = alignment.aligned(image, lambda p: restore.align(p, models))
    infer = opening.runner(landmarks, False)
    for device in (('CPU',) if cpu else ('GPU', 'CPU')):
        try:
            decode, devices = recovery.runner(models/'gfpgan-v1.4-fp32.onnx', device)
            results = predict(raw, decode, infer)
            break
        except RuntimeError:
            if device == 'CPU':
                raise
    target.mkdir(parents=True)
    info = dict(device=devices, candidates=[], note='单图生成示意。分数描述图像清晰度和回放吻合度，不能解释为身份概率。')

    def png(name, pic):
        ok, data = cv2.imencode('.png', pic)
        if not ok:
            raise RuntimeError('Could not encode output')
        with (target/name).open('xb') as file:
            file.write(data.tobytes())

    png('input.png', raw)
    for index, (name, pic, scores, replay) in enumerate(results, 1):
        png(f'candidate-{index}.png', pic)
        png(f'replay-{index}.png', replay)
        info['candidates'].append(dict(index=index, method=name, scores=scores))
    with (target/'scores.json').open('x', encoding='utf8') as file:
        json.dump(info, file, indent=2, ensure_ascii=False, allow_nan=False)
    return info


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path, help='New directory for this input')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, required=True)
    parser.add_argument('--cpu', action='store_true', help='Use CPU for GFPGAN')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    run_file(args.source, args.target, args.models, args.landmarks, cpu=args.cpu)
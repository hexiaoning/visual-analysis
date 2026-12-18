"""Generate alternative eye and lip interiors before decoding, from one aligned view."""
import cv2
import numpy as np

import portrait_shape_statistics as shape
from portrait_preimage import BlockMeanCamera
from portrait_screen_hypotheses import _check


def _window(t):
    z = np.clip(t, 0., 1.)
    return z*z*(3.-2.*z)


def _coords(center, u, v, scale):
    y, x = np.indices((512, 512), np.float32)
    a, b = (x-float(center[0]))/scale, (y-float(center[1]))/scale
    return a*u[0]+b*u[1], a*v[0]+b*v[1]


def _eye(x, y, half, aperture, pupil):
    # Coordinates in units of 1/128 interocular distance. Only the aperture
    # changes. The iris is occluded by the lids, not stretched with them.
    arch = np.clip(1.-(x/half)**2, 0., 1.)**.83
    top, bottom = -.57*aperture*arch, .43*aperture*arch
    inside = _window((y-top+1.5)/3.)*_window((bottom-y+1.5)/3.)
    r = np.hypot(x-pupil[0], y-pupil[1])
    iris = _window((11.8-r)/2.)
    field = .96-.28*np.abs(x)/half-.56*np.exp(-.5*((y-top)/4.)**2)
    field = field*(1.-iris)+iris*(-1.-.9*np.exp(-.5*(r/5.)**2))
    field += 1.35*np.exp(-.5*(((x-pupil[0]+3.)/2.)**2+((y-pupil[1]+3.)/2.)**2))
    stroke = -1.36*np.exp(-.5*((y-top)/1.85)**2)-.48*np.exp(-.5*((y-bottom)/1.55)**2)
    crease = -.48*np.exp(-.5*((y-top+5.)/1.9)**2)
    return (inside*field+stroke+crease)*_window((half+3.-np.abs(x))/6.)


def _lips(x, y, half, gap, curve, bright):
    # Low frequency cavity and reflected light. Do not prescribe tooth shapes.
    end = np.minimum((x/half)**2, 1.)
    arch = (1.-end)**.8
    y = y+curve*end
    h = gap*.5*arch
    interior = _window((h-np.abs(y)+1.75)/3.5)
    shade = -1.4+bright*_window((h-y)/max(2., gap*.45))*arch
    line = -.95*np.exp(-.5*((y+h)/1.85)**2)-.55*np.exp(-.5*((y-h)/1.85)**2)
    edge = .62*np.exp(-.5*((y-h-5.)/3.2)**2)
    return (interior*shade+line+edge)*_window((half+6.-np.abs(x))/11.)


def proposals(anchor, points):
    """A low-resolution guide and per-region masks, in two opposite directions."""
    _check(anchor)
    eyes, u, v, scale = shape.frame(points)
    u, v, scale = np.float32(u), np.float32(v), np.float32(scale)
    state = shape.measurements(points)
    image = anchor.astype('f')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = cv2.GaussianBlur(gray, (0, 0), 9.)
    contrast = np.sqrt(cv2.GaussianBlur((gray-flat)**2, (0, 0), 12.)+1.)
    strength = np.clip(contrast*1.36, 19., 53.)
    for sign in [1, -1]:
        adjusted = gray.copy()
        regions = []
        for j, center in enumerate(eyes):
            start = 60+8*j
            half = float(np.clip((points[start+4]-points[start])@u/(2.*scale), 16., 31.))
            pupil = (points[96+j]-center)/scale
            pupil = (float(np.clip(pupil@u, -6., 6.)), float(np.clip(pupil@v, -2., 2.)))
            x, y = _coords(center, u, v, scale)
            gap = float(np.clip(state[0]*1.17+sign*9., 2., 25.))
            pattern = _eye(x, y, half, gap, pupil)
            blend = _window((1.15-np.hypot(x/(half+5.), y/22.))/.46)
            adjusted += blend*(flat+strength*pattern-gray)
            regions.append(_window((1.23-np.hypot(x/(half+17.), y/31.))/.53))
        center = .5*(points[90]+points[94])
        x, y = _coords(center, u, v, scale)
        half = float(np.clip(.5*state[3], 32., 81.))
        gap = float(np.clip(state[4]*1.14-sign*15., 1., 38.))
        curve = float(np.clip(state[5]-sign*4., -10., 20.))
        bright = 2.8 if state[4] >= 9. else .4
        pattern = _lips(x, y, half, gap, curve, bright)
        blend = _window((1.12-np.hypot(x/(half+8.), y/32.))/.45)
        adjusted += blend*(flat+strength*pattern-gray)
        mouth = _window((1.23-np.hypot(x/(half+19.), y/46.))/.52)
        guide = np.uint8(np.rint(np.clip(image+(adjusted-gray)[..., None], 0., 255.)))
        small = cv2.resize(guide, (128, 128), interpolation=cv2.INTER_AREA)
        yield sign, cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC), np.maximum(*regions), mouth


def bridge_edge(anchor, points):
    """Detect a persistent high-contrast edge spanning the space between the eyes."""
    _check(anchor)
    centers, u, v, scale = shape.frame(points)
    shift = centers.mean(0)-scale*(u*24.+v*24.)
    matrix = np.float32(np.column_stack([scale*u, scale*v, shift]))
    gray = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpAffine(gray, matrix, (49, 49), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    slope = cv2.Sobel(cv2.GaussianBlur(patch.astype('f'), (3, 3), .75), -1, 0, 1, scale=.125)
    energy = np.abs(slope[5:-5, 2:-2]) >= 11.
    # Permit a curved frame and gaps due to reflections, but no arbitrary jumps.
    hits = np.zeros(energy.shape[0], np.int32)
    for column in energy.T:
        candidates = np.pad(hits, 1)
        hits = column+np.maximum.reduce([candidates[:-2], hits, candidates[2:]])
    return int(hits.max()) >= .68*energy.shape[1]


def decode_parts(anchor, decode, infer, *, protect_bridge=False):
    """Re-synthesize the face before selecting regions. Avoid copying any guide pixels."""
    points = shape.locate(anchor, infer)
    locked = protect_bridge and bridge_edge(anchor, points)
    donors = {}
    for sign, guide, eyes, mouth in proposals(anchor, points):
        pic = decode(guide)
        _check(pic)
        donors[sign] = pic.astype('f')-anchor
    for eye, lip in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
        if locked:
            if eye != lip:
                continue
            _, _, down, scale = shape.frame(points)
            # Keep the entire eye band and nasal bridge unchanged, including
            # the lens rims. Feather only inside the lower face.
            mid = points[54]
            y, x = np.indices((512, 512), np.float32)
            depth = ((x-mid[0])*down[0]+(y-mid[1])*down[1])/scale
            lower = mouth*_window(depth/18.)
            proposal = anchor+lower[..., None]*donors[lip]
            eye = 0
        else:
            proposal = anchor+eyes[..., None]*donors[eye]+mouth[..., None]*donors[lip]
        yield (eye, lip), np.uint8(np.rint(np.clip(proposal, 0., 255.)))


def alternatives(raw, anchor, decode, infer):
    """Require a valid original anchor and exact area replay after each edit."""
    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not camera.contains(raw, anchor)):
        raise ValueError('Expected one 32px area observation and a compatible 512px view')
    for key, draft in decode_parts(anchor, decode, infer):
        error = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        pic = camera.project_smooth(raw, draft)
        if not camera.contains(raw, pic):
            raise ArithmeticError('Failed area replay')
        yield key, pic, error


def distinct_sets(pictures, infer):
    """Require a stable change of both eyes or the mouth plus fine detail."""
    from itertools import combinations
    import portrait_opening as opening
    import portrait_shared_appearance as shared
    from portrait_texture_alignment import descriptors

    measures = [opening.measure(pic, infer) for pic in pictures]
    bands = [shared.band(pic, (.8, 4.)) for pic in pictures]
    strengths = [float(descriptors(pic)[4].std()) for pic in pictures]
    evidence = {}
    for i, j in combinations(range(len(pictures)), 2):
        score = shared.distance(bands[i], bands[j])
        region = opening.change(measures[i], measures[j], score)
        if region is not None:
            evidence[i, j] = region
    return measures, strengths, evidence


def _largest(valid, costs, evidence, required):
    """Maximum pairwise distinguishable group. Prefer the primary for ties."""
    from itertools import combinations

    for k in range(len(valid), 0, -1):
        sets = [ids for ids in combinations(valid, k)
                if required.issubset(ids) and all(pair in evidence for pair in combinations(ids, 2))]
        if sets:
            return min(sets, key=lambda ids: (0 not in ids, sum(costs[i] for i in ids), ids))
    return (0,)


def choose(strengths, costs, evidence, *, recall=False):
    """In recall mode allow mutually different extremes to bracket the primary."""
    n = len(strengths)
    if (n != len(costs) or not 1 <= n <= 5 or not np.isfinite(costs).all()
            or not np.isfinite(strengths).all() or min(costs) < 0 or min(strengths) < 0):
        raise ValueError('Invalid view information')
    limit = 4. if recall else 3.
    valid = [0]+[i for i in range(1, n) if .78*strengths[0] <= strengths[i] <= 1.35*strengths[0]
                 and costs[i] <= limit]
    return _largest(valid, costs, evidence, set() if recall else {0})


def predict(raw, detail, decode, infer, *, recall=False):
    """Use one aligned area observation with supplied local model functions."""
    from portrait_detail_branches import restore
    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected a 32px BGR8 observation')
    camera = BlockMeanCamera(16)
    anchor = camera.project_smooth(raw, decode(restore(raw, detail)))
    if not camera.contains(raw, anchor):
        raise ArithmeticError('Invalid primary')
    results = [((0, 0), anchor, 0.)]
    results.extend(alternatives(raw, anchor, decode, infer))
    _, strengths, evidence = distinct_sets([p for _, p, _ in results], infer)
    keep = choose(strengths, [cost for _, _, cost in results], evidence, recall=recall)
    return [results[i] for i in keep]


def screen_pool(raw, records, decode, infer):
    """Use the full screen model. Never replace an accepted screen hypothesis."""
    import portrait_glare_hypotheses as glare
    from itertools import combinations

    _check(raw)
    current = list(records)
    if not current:
        return [], ()
    observed = glare.degrid(raw)
    anchor = current[0][1]
    results = list(current)
    for (eye, lip), pic in decode_parts(anchor, decode, infer, protect_bridge=True):
        score, replay = glare.score(observed, pic)
        results.append((f'aperture{eye:+}{lip:+}', pic, score, replay))
    _, strength, evidence = distinct_sets([p for _, p, _, _ in results], infer)
    prior = range(len(current))
    # Existing views have already passed the upstream pairwise checks.
    evidence.update({pair: 'prior' for pair in combinations(prior, 2)})
    valid = list(prior)
    for j in range(len(current), len(results)):
        info = results[j][2]
        if (glare.plausible(info) and info['mean'] >= current[0][2]['mean']-.035
                and .78*strength[0] <= strength[j] <= 1.35*strength[0]):
            valid.append(j)
    return results, _largest(valid, [s['error'] for _, _, s, _ in results], evidence, set(prior))


def screen_predict(raw, velocity, detail, decode, infer):
    import portrait_haar_flow as haar

    records = haar.screen_predict(raw, velocity, detail, decode, infer)
    results, ids = screen_pool(raw, records, decode, infer)
    return [results[i] for i in ids]


def expand(raw, existing, decode, infer):
    """Preserve the original set. Return a separate panel of aperture alternatives.

    Each panel has its own diversity check. Do not flatten the two panels or
    present a second copy of the primary as a different look.
    """
    camera = BlockMeanCamera(16)
    existing = list(existing)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not existing or existing[0][0] != 0
            or not all(camera.contains(raw, p) for _, p, _ in existing)):
        raise ValueError('A retained primary and compatible views are required')
    anchor = existing[0][1]
    rows = [((0, 0), anchor, 0.)]
    rows.extend(alternatives(raw, anchor, decode, infer))
    _, strengths, evidence = distinct_sets([p for _, p, _ in rows], infer)
    keep = choose(strengths, [cost for _, _, cost in rows], evidence, recall=True)
    return existing, [rows[i] for i in keep if i != 0]


def portfolio(raw, velocity, detail, decode, infer):
    """Single-input high-recall route with an unchanged primary panel."""
    import portrait_haar_flow as haar

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected one aligned 32px area observation')
    return expand(raw, haar.predict(raw, velocity, detail, decode), decode, infer)

"""Test edge-normal resampling and texture transfer on aligned single exposures."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route
from portrait_covering_1046 import preserve
from portrait_cross_view_1046 import eligible
from portrait_exposure_replay_1038 import choose, screen


def blur(a, width):
    return cv2.GaussianBlur(a, (0, 0), width)


def luma(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)


def contract(x, scale):
    """Sample away from the inflection line on both sides of an edge."""
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[2] != 3 or not 0 < scale <= 4:
        raise ValueError('expected float BGR and a positive scale up to four')
    y = blur(luma(x), scale)
    dx, dy = (cv2.Sobel(y, -1, i, 1-i, scale=.125) for i in (1, 0))
    norm = np.sqrt(dx*dx + dy*dy + 1.)
    nx, ny = dx/norm, dy/norm
    h, w = y.shape
    v, u = np.indices((h, w), dtype='f')

    def sample(z, t):
        return cv2.remap(z, u+t*nx, v+t*ny, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)

    # On the dark side curvature is positive. Move towards lower intensity.
    curvature = sample(y, scale) + sample(y, -scale) - 2*y
    shift = -scale*np.tanh(3*curvature/(scale*norm))
    return sample(x, shift)


def proposals(raw, priors, *, restrained=False):
    if (raw.shape != (512, 512, 3) or priors.shape != (2, 512, 512, 3)
            or raw.dtype != np.uint8 or priors.dtype != np.uint8):
        raise ValueError('expected aligned BGR8 input and two decoder outputs')
    clean = screen_route(raw)[0].astype('f')
    base = contract(contract(clean, 2.4), 1.25)
    out = []
    for guide in priors.astype('f'):
        # Guide broad structure and pores separately. Keep intermediate
        # frequencies anchored on the edge locations of the source.
        texture = luma(guide-blur(guide, 1.45))
        contour = blur(guide-clean, 4.5)
        if restrained:
            for weight in (.18, .32, .46):
                a = clean + .18*(base-clean) + .28*contour
                a += weight*texture[..., None]
                out.append(np.clip(np.rint(a), 0, 255).astype('uint8'))
            continue
        for fraction in (0., .45, .85):
            a = clean + fraction*(base-clean) + .28*contour
            a += .82*texture[..., None]
            out.append(np.clip(np.rint(a), 0, 255).astype('uint8'))
    return preserve(raw, np.stack(out))


def extend(record, count):
    """Reserve all previously selected slots and maximize distinct additions."""
    if not 0 <= count <= len(record['rows']):
        raise ValueError('invalid number of saved candidates')
    links = {tuple(sorted(edge)) for edge in record['links']}
    values = []
    for j, row in enumerate(record['rows']):
        usable = j >= count and eligible(row) and all((i,j) in links for i in range(count))
        values.append(row['eye']+row['train'] if usable else None)
    return list(range(count)) + choose(values, sorted(links))


def augment(raw, selected, priors, cal, detect, *, restrained=False, equalize=False):
    extra = balanced(raw, priors) if equalize else proposals(raw, priors, restrained=restrained)
    pics = np.concatenate([selected, extra])
    rec = screen(raw, pics, cal, detect, shape_cutoff=.16)
    rec['free'] = rec['ids']
    rec['ids'] = extend(rec, len(selected))
    rec['count'] = len(selected)
    return pics, rec


def transfer(clean, guide):
    """Match fine band energy while retaining the sign of measured detail."""
    y = luma(clean)
    z = luma(guide)
    hi = y-blur(y, 1.35)
    target = z-blur(z, 1.35)
    xx, xy, yy = (blur(t, 5.) for t in (hi*hi, hi*target, target*target))
    # Remove the component of generated texture already present in the input.
    residual = target-hi*xy/(xx+.05)
    scale = np.clip(np.sqrt((yy+.08)/(xx+.08)), 1., 2.8)
    return hi*(scale-1.), residual


def balanced(raw, priors):
    clean = screen_route(raw)[0].astype('f')
    out = []
    for guide in priors.astype('f'):
        boost, innovation = transfer(clean, guide)
        contour = blur(guide-clean, 4.5)
        mid = blur(guide-clean, 1.35)-contour
        for amount in (.25, .45, .65):
            a = clean + .28*contour + .2*mid
            a += (.85*boost+amount*innovation)[...,None]
            out.append(np.clip(np.rint(a), 0, 255).astype('uint8'))
    return preserve(raw, np.stack(out))


def protect_features(base, extras):
    """Keep the selected rendering where it supplies strong facial edges."""
    from portrait_scale_residual import REGIONS
    if base.shape != (512, 512, 3) or extras.shape != (6, 512, 512, 3):
        raise ValueError('expected aligned views')
    if base.dtype != np.uint8 or extras.dtype != np.uint8:
        raise ValueError('expected BGR8')
    v, u = np.indices(base.shape[:2], dtype='f')
    area = np.zeros_like(v)
    for k, (x, y) in enumerate(REGIONS):
        w, h = ((64, 24), (64, 24), (38, 28), (77, 27))[k]
        area = np.maximum(area, np.exp(-.5*(((u-x)/w)**2 + ((v-y)/h)**2)))
    a = base.astype('f')
    y = blur(luma(a), 1.6)
    dx, dy = (cv2.Sobel(y, -1, i, 1-i, scale=.125) for i in (1, 0))
    strength = np.sqrt(blur(dx*dx + dy*dy, 5.))
    weight = area * strength/(strength + 1.)
    out = []
    for j in (0, 3):
        b = extras[j].astype('f')
        for gain in (.5, 1., 1.75):
            local = np.clip(gain*weight, 0., 1.)[...,None]
            out.append(np.clip(np.rint(b+local*(a-b)), 0, 255).astype('uint8'))
    return np.stack(out)


def route(record):
    """Consider replacements only for a single marginal, non-screen result."""
    count = record['count']
    original = list(range(count))
    if count != 1 or record['screen'] or not 0 <= record['margin'] < 1.:
        return original
    rows = record['rows']
    choices = [j for j, row in enumerate(rows)
               if eligible(row) and row['edge'] >= .90*rows[0]['edge']]
    return [max(choices, key=lambda j: rows[j]['eye']+rows[j]['train'])] if choices else original


def refine(raw, selected, priors, cal, detect):
    from portrait_reference_gate_1031 import features
    if len(selected) != 1 or screen_route(raw)[2]:
        return selected.copy()
    margin = float((features(selected[0])-cal[0])@cal[1])
    if not 0 <= margin < 1.:
        return selected.copy()
    pics = np.concatenate([selected, protect_features(selected[0], balanced(raw, priors))])
    rec = screen(raw, pics, cal, detect, shape_cutoff=.16)
    rec.update(count=1, screen=False, margin=margin)
    return pics[route(rec)]
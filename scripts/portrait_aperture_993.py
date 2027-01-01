"""Single-crop eye and mouth aperture hypotheses before neural decoding."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route, project, ROI
from portrait_guided_prior_989 import select
from portrait_retain_anchor import distinct_views

MODES = ((-1, -1), (-1, 1), (1, -1), (1, 1))
FEATURES = ((195, 239, 54, 13), (317, 239, 54, 13), (256, 370, 82, 17))


def seams(image):
    """Estimate dark eyelid and lip seams with smooth offsets across columns."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 512px BGR8 portrait")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    low = cv2.GaussianBlur(gray, (0, 0), 2.)
    band = cv2.GaussianBlur(low, (0, 0), 10.)-low
    paths = []
    for x, y, w, h in FEATURES:
        rows = np.arange(-h, h+1, dtype='f')[:, None]
        patch = band[y-h:y+h+1, x-w:x+w+1]
        strength = cv2.GaussianBlur(patch, (0, 1), 9.)
        logits = np.clip(strength/6., -5., 5.)-1.5*(rows/h)**2
        weights = np.exp(logits)
        center = (rows*weights).sum(0)/weights.sum(0)
        paths.append(y+cv2.GaussianBlur(center[None], (0, 1), 8.)[0])
    return paths


def coordinates(paths, eyes, mouth):
    if len(paths) != 3 or (eyes, mouth) not in MODES:
        raise ValueError("Expected three seams and an aperture mode")
    v, u = np.indices((512, 512), dtype='f')
    for (x, y, w, h), path, sign in zip(FEATURES, paths, (eyes, eyes, mouth)):
        if np.shape(path) != (2*w+1,) or not np.all(np.abs(path-y) <= h+.001):
            raise ValueError("Out-of-range seam")
        crop = np.s_[y-4*h:y+4*h+1, x-w:x+w+1]
        z = (v[crop]-path)/h
        taper = np.cos((u[crop]-x)*np.pi/(2*w))**2
        # Negative sign compresses the aperture. The Gaussian displacement
        # returns to zero away from the seam and never reverses row order.
        gain = .95 if sign < 0 else -.59
        v[crop] += gain*h*taper*z*np.exp(-.5*z*z)
    return np.stack((u, v), axis=-1)


def generate(source, anchor, predict):
    if anchor.shape != (512, 512, 3) or anchor.dtype != np.uint8:
        raise ValueError("Expected an aligned boundary prediction")
    clean = screen_route(source)[0]
    guide = cv2.addWeighted(clean, .45, anchor, .55, 0.)
    paths = seams(guide)
    out = []
    for mode in MODES:
        warped = cv2.remap(guide, coordinates(paths, *mode), None, cv2.INTER_CUBIC)
        out.append(predict(warped))
    return np.stack([source, anchor, *out])


def filter_replay(bank, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected input, anchor and four aperture hypotheses")
    clean = screen_route(bank[0])[0]
    sigma, pics, replay = project(clean, bank[2:])
    full = np.stack([*bank[:2], *pics])
    scores = [float(detect(p)) for p in pics]
    meta = select(clean, full, scores)
    errors = [float(np.mean(np.abs(p[ROI].astype('f')-clean[ROI]))) for p in replay]
    eligible = [j for j in range(2, 6) if scores[j-2] >= .32 and meta['fit'][j] >= .55
                and meta['edge'][j] >= meta['edge'][1]]
    best = min((errors[j-2] for j in eligible), default=np.inf)
    distinct = distinct_views(full, clean)
    chosen = []
    for j in sorted(eligible, key=lambda k: errors[k-2]):
        if errors[j-2] <= best*1.25+.5 and all(distinct(j, k) for k in chosen):
            chosen.append(j)
    meta.update(ids=chosen or [1], sigma=sigma, errors=errors)
    return full, replay, meta


def tone_replay(pic, clean, sigma):
    """Apply a bounded per-channel exposure fit only to the simulated observation."""
    if (any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (pic, clean))
            or not 0 < sigma <= 7.):
        raise ValueError("Expected aligned BGR8 portraits and a valid blur width")
    y = cv2.GaussianBlur(pic.astype('f'), (0, 0), sigma)
    x = clean[ROI].astype('f')
    a, b = y[ROI].mean((0, 1)), x.mean((0, 1))
    cov = ((y[ROI]-a)*(x-b)).mean((0, 1))
    var = ((y[ROI]-a)**2).mean((0, 1))
    gain = np.clip((cov+16.)/(var+16.), .6, 1.45)
    bias = np.clip(b-a*gain, -48., 48.)
    # Optimize the same absolute deviation used to rank the replays.
    for _ in range(4):
        w = 1./np.maximum(2., np.abs(y[ROI]*gain+bias-x))
        w /= w.sum((0, 1))
        a, b = (w*y[ROI]).sum((0, 1)), (w*x).sum((0, 1))
        cov = (w*(y[ROI]-a)*(x-b)).sum((0, 1))
        var = (w*(y[ROI]-a)**2).sum((0, 1))
        gain = np.clip((cov+16.)/(var+16.), .6, 1.45)
        bias = np.clip(b-a*gain, -48., 48.)
    # Only correct very broad shading, much wider than an eye or lip.
    residual = clean.astype('f')-(y*gain+bias)
    small = cv2.resize(residual, (32, 32), interpolation=cv2.INTER_AREA)
    shading = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.), (512, 512))
    replay = np.rint(y*gain+bias+np.clip(shading, -12., 12.)).clip(0, 255).astype('uint8')
    err = float(np.abs(replay[ROI].astype('f')-x).mean())
    return replay, err, gain.tolist(), bias.tolist()


def recover_selection(bank, meta):
    """Try unchanged sharp decodes if projection rejected all four options."""
    if meta['ids'] != [1]:
        return 'projected', meta['ids'], {}
    clean = screen_route(bank[0])[0]
    costs = {}
    kept = []
    for j in meta['baseline']['ids']:
        if j == 1:
            continue
        _, err, gain, bias = tone_replay(bank[j], clean, meta['sigma'])
        costs[j] = dict(error=err, gain=gain, bias=bias)
        if err <= min(meta['errors'])*1.25+.5:
            kept.append(j)
    return ('direct', kept, costs) if kept else ('boundary', [1], costs)
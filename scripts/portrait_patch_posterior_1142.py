"""Local contour disagreement after exact replay, insensitive to small translations."""
import cv2
import numpy as np

CENTERS = ((193, 233), (319, 233), (256, 370))


def patches(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected aligned 512px BGR8")
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    out = []
    for x, y in CENTERS:
        crop = gray[y-36:y+36, x-56:x+56]
        # Compare signed fine contours, suppressing low-frequency exposure changes.
        layer = (cv2.GaussianBlur(crop, (0, 0), 1.25)
                 - cv2.GaussianBlur(crop, (0, 0), 3.6))
        rms = np.sqrt(16. + cv2.boxFilter(layer**2, -1, (17, 17)))
        out.append(layer/rms)
    return np.stack(out)


def disagreement(a, b):
    if a.shape != (3, 72, 112) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("invalid feature grid")

    def one(u, v):
        center = u[4:-4, 4:-4]
        # Search translations up to four pixels, in both directions.
        corr = cv2.matchTemplate(v, center, cv2.TM_CCORR)
        energy = cv2.boxFilter(v*v, -1, (104, 64), normalize=False)[32:41, 52:61]
        denom = energy + (center*center).sum()
        return float(np.min(np.maximum(0., denom-2*corr)/(denom+100.)))

    return float(np.median([min(one(u, v), one(v, u)) for u, v in zip(a, b)]))

def select(obs, bank, report, threshold=.30):
    """Check replay before supplementing the existing candidate graph."""
    from portrait_feature_fidelity_1051 import camera_for
    from portrait_portfolio_1141 import portfolio
    cam = camera_for(obs)
    if (not 0 < threshold < 1 or len(report['rows']) != len(bank)
            or not all(cam.contains(obs, pic) for pic in bank)):
        raise ValueError("invalid bank, threshold or replay")
    values = []
    for r in report['rows']:
        eye, train, detect = r['eye'], r['train'], r['detector']
        valid = (np.isfinite([eye, train, detect]).all() and r['clear']
                 and detect >= .32 and min(eye, train) >= .55)
        values.append(eye + train if valid else None)
    codes = {i: patches(x) for i, x in enumerate(bank) if values[i] is not None}
    links = set(map(tuple, report['links']))
    extra = []
    for i in codes:
        for j in codes:
            if i < j and (i, j) not in links:
                score = disagreement(codes[i], codes[j])
                if score > threshold:
                    extra.append((i, j, score))
                    links.add((i, j))
    return dict(extra=extra, **portfolio(values, sorted(links)))


def render(obs, prior):
    """Vary inner contours around a single learned restoration, holding block means fixed."""
    from portrait_feature_fidelity_1051 import camera_for
    cam = camera_for(obs)
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('invalid portrait')
    base = prior.astype('f')
    lo = cv2.GaussianBlur(base, (0, 0), 7.)
    texture = base - lo
    v, u = np.indices((512, 512), dtype='f')
    bank = [cam.project_smooth(obs, prior)]
    for direction in (-1., 1.):
        for scale, turn, height in ((.21, .13, .18), (-.24, .16, .26), (.12, -.23, -.32)):
            dx, dy = np.zeros_like(u), np.zeros_like(v)
            for j, (cx, cy) in enumerate(CENTERS):
                x, y = u-cx, v-cy
                radius = 48 if j < 2 else 66
                side = -1 if j == 1 else 1
                w = direction*np.exp(-.5*((x/radius)**4 + (y/31)**4))
                dx += w*(scale*x-turn*side*y)
                dy += w*(height*y+turn*side*x)
            altered = lo + cv2.remap(texture, u+dx, v+dy, cv2.INTER_CUBIC)
            bank.append(cam.project_smooth(obs, np.uint8(np.clip(np.rint(altered), 0, 255))))
    return np.stack(bank)
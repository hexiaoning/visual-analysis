"""Learn coherent motion alternatives before pooling local spectral estimates."""
import cv2
import numpy as np

from portrait_camera_979 import pixels, screen_route
from portrait_guided_prior_989 import select
from portrait_local_spectrum_995 import GATE, RADIUS, ROWS, SIDE, TILES, WINDOW, describe, spectra


def shifts(cross):
    """Subpixel displacement from whitened low-frequency cross-power."""
    if cross.ndim != 4 or cross.shape[1:] != (4, 65, 33):
        raise ValueError("Expected four temporal spectra per tile")
    raw = np.zeros((*cross.shape[:2], SIDE, SIDE//2+1), 'complex64')
    raw[:, :, ROWS, :33] = (cross/(abs(cross)+.001)**.8
                            *np.exp(-.5*(RADIUS/8.)**2)*GATE)
    corr = np.fft.irfft2(raw, s=(SIDE, SIDE), axes=(-2, -1))
    corr = np.roll(corr, (24, 24), axis=(-2, -1))[:, :, :49, :49]
    peak = corr.reshape(*cross.shape[:2], -1).argmax(-1)
    dy, dx = np.divmod(peak, 49)
    n, t = np.indices(peak.shape)
    center = corr[n, t, dy, dx]
    def refine(u, v):
        l = corr[n, t, (dy-v).clip(0, 48), (dx-u).clip(0, 48)]
        r = corr[n, t, (dy+v).clip(0, 48), (dx+u).clip(0, 48)]
        return np.clip(.5*(r-l)/np.maximum(2*center-l-r, 1.e-7), -.5, .5)
    ok = (center > 1.e-7) & (dx > 0) & (dx < 48) & (dy > 0) & (dy < 48)
    d = np.stack([dx-24+refine(1, 0), dy-24+refine(0, 1)], -1)
    return np.where(ok[..., None], d, 0.).astype('f')


def group_motion(fields):
    """Discard translations, then learn four modes across whole faces."""
    if (fields.ndim != 4 or fields.shape[1:] != (49, 4, 2)
            or not np.isfinite(fields).all() or not len(fields)):
        raise ValueError("Expected finite 7x7 motion fields")
    f = fields.transpose(0, 2, 1, 3).reshape(-1, 7, 7, 2)
    f = f-np.median(f[:, 1:6, 1:6], axis=(1, 2), keepdims=True)
    f = np.stack([cv2.GaussianBlur(v.clip(-12., 12.), (5, 5), .85) for v in f])
    f -= f.mean((1, 2), keepdims=True)
    v = f[:, 1:6, 1:6].reshape(len(f), -1)
    # Deterministic seeds in opposite directions along the two dominant axes.
    _, basis = np.linalg.eigh(v.T@v)
    proj = v@basis[:, -2:]
    initial = np.concatenate([proj.argmin(0), proj.argmax(0)])
    centers = v[initial]
    for _ in range(20):
        ids = np.argmin(((v[:, None]-centers)**2).sum(2), axis=1)
        centers = np.stack([v[ids == j].mean(0) if np.any(ids == j) else centers[j]
                            for j in range(4)])
    modes = np.stack([f[ids == j].mean(0) if np.any(ids == j) else np.zeros_like(f[0])
                      for j in range(4)])
    return ids.reshape(-1, 4), modes.reshape(4, 49, 2)


def phase(d):
    freq = (d[..., 0, None, None]*np.arange(33)/SIDE+
            d[..., 1, None, None]*np.fft.fftfreq(SIDE)[ROWS, None])
    return np.exp(-2j*np.pi*freq).astype('complex64')


def fit(model):
    desc, power, cross, target = model
    disp = np.concatenate([shifts(c) for c in np.split(cross, len(cross)//49)])
    ids, modes = group_motion(disp.reshape(-1, 49, 4, 2))
    labels = np.repeat(ids, 49, axis=0)
    return disp, labels, modes


def render(y, model, learned):
    desc, power, cross, target = model
    disp, labels, modes = learned
    ft = spectra(y)
    query = describe(ft)
    spread = np.maximum(.35, desc.std(0))
    dist = np.mean(((query[:, None]-desc)/spread)**2, axis=2)
    n = np.indices((7, 7)).reshape(2, -1).T
    spatial = np.sum((n[:, None]-n)**2, axis=2)
    dist += .012*np.tile(spatial, (1, len(desc)//49))
    correction = np.zeros((49, 4, SIDE, SIDE//2+1), 'complex64')
    for j in range(49):
        for k in range(4):
            rows, heads = np.nonzero(labels == k)
            if not len(rows):
                continue
            best = np.argsort(dist[j, rows], kind='stable')[:32]
            ix, t = rows[best], heads[best]
            w = 1./(.1+dist[j, ix])
            w = (w/w.sum())[:, None, None]
            def smooth(a):
                b = cv2.GaussianBlur(np.roll(a, 32, 0), (5, 5), 1.)
                return np.roll(b, -32, 0)
            a = smooth((power[ix]*w).sum(0))
            b = smooth((target[ix, t]*w).sum(0))
            z = (cross[ix, t]*phase(-disp[ix, t])*w).sum(0)
            z = smooth(z.real)+1j*smooth(z.imag)
            floor = .0005+.000005*RADIUS**2
            gain = (z+.25*a+floor)/(1.25*a+floor)
            amp = np.sqrt((b+floor)/(a+floor))
            gain *= np.clip(amp/(abs(gain)+.05), 1., 3.)
            gain = gain*phase(modes[k, j])-1.
            correction[j, k, ROWS, :33] = ft[j]*GATE*gain/np.maximum(1., abs(gain)/4.)
    delta = np.fft.irfft2(correction, s=(SIDE, SIDE), axes=(-2, -1))
    total = np.zeros((4, 512, 512), 'f')
    norm = np.zeros((512, 512), 'f')
    for r, d in zip(TILES, delta):
        total[(slice(None), *r)] += d*WINDOW
        norm[r] += WINDOW**2
    return np.clip(total/np.maximum(norm, .25), -40., 40.)


def candidates(bank, model, learned, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected six aligned BGR8 faces")
    clean = screen_route(bank[0])[0]
    delta = render(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), model, learned)
    pics = np.stack([*bank[:2], *[pixels(bank[1].astype('f')+d[..., None]) for d in delta]])
    meta = select(clean, pics, [float(detect(q)) for q in pics[2:]])
    return pics, meta


def extremes(modes):
    if modes.shape != (4, 49, 2) or not np.isfinite(modes).all():
        raise ValueError("Expected four finite motion templates")
    center = modes.reshape(4, 7, 7, 2)[:, 1:6, 1:6]
    diff = center[:, None]-center[None]
    d = np.sum(diff**2, axis=(2, 3, 4))
    return max(((i, j) for i in range(4) for j in range(i+1, 4)), key=lambda p: d[p])


def decode(bank, modes, predict):
    """Use opposed motion templates as cues before and after neural decoding."""
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected four motion predictions and two source views")
    clean = screen_route(bank[0])[0]
    outputs, guided = [], []
    y, x = np.indices((512, 512), dtype='f')
    for k in extremes(modes):
        # Tile centers begin at (112,144) with stride 48.
        v = cv2.remap(modes[k].astype('f').reshape(7, 7, 2), (x-112)/48., (y-144)/48.,
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        z = cv2.remap(clean, x-v[..., 0], y-v[..., 1], cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT_101)
        cue = cv2.addWeighted(z, .45, bank[2+k], .55, 0.)
        p = predict(cue)
        outputs.append(p)
        diff = cue.astype('f')-p
        low = cv2.GaussianBlur(diff, (0, 0), 2.5)
        dc = cv2.GaussianBlur(diff, (0, 0), 12.)
        guided.append(pixels(p.astype('f')+np.clip(.65*low-.45*dc, -28., 28.)))
    return np.stack([*bank[:2], *outputs, *guided])
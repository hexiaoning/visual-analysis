"""Local frequency transfer from independent exposure sequences.

Learn four conditional complex gains on overlapping tiles. Only aggregate
cross-power, energy and descriptors are used at inference, never sharp pixels.
"""
import cv2
import numpy as np

from portrait_camera_979 import pixels, screen_route
from portrait_guided_prior_989 import select

SIDE = 128
WINDOW = np.outer(np.hanning(SIDE), np.hanning(SIDE)).astype('f')
ROWS = np.r_[0:33, 96:128]
RADIUS = np.hypot(np.fft.fftfreq(SIDE)[ROWS, None]*SIDE, np.arange(33))
GATE = (np.clip((RADIUS-1.)/3., 0., 1.)*np.clip((32.-RADIUS)/8., 0., 1.)).astype('f')
TILES = tuple((slice(y, y+SIDE), slice(x, x+SIDE))
              for y in range(80, 369, 48) for x in range(48, 337, 48))


def spectra(y):
    if y.shape != (512, 512) or y.dtype != np.uint8:
        raise ValueError("Expected aligned grayscale bytes")
    patches = np.stack([y[r] for r in TILES]).astype('f')
    means = (patches*WINDOW).sum((1, 2), keepdims=True)/WINDOW.sum()
    ft = np.fft.rfft2((patches-means)*WINDOW)[:, ROWS, :33]
    return ft.astype('complex64')


def describe(ft):
    # Angular power and radial decay, robust to constant illumination offsets.
    energy = np.log(1.+np.abs(ft))
    theta = np.linspace(0., np.pi, 12, endpoint=False)
    radii = np.array([3., 6., 10., 16., 23., 29.])[:, None]
    x = (radii*np.cos(theta)).astype('f')
    y = (radii*np.sin(theta)).astype('f')
    profiles = np.stack([cv2.remap(cv2.GaussianBlur(np.roll(q, 32, 0), (0, 0), 1.4),
                                   abs(x), 32+np.where(x<0, -y, y), cv2.INTER_LINEAR)
                         for q in energy])
    return (profiles-profiles[:, :2].mean((1, 2), keepdims=True)).reshape(len(ft), -1)


def example(y, refs):
    if refs.shape != (4, 512, 512) or refs.dtype != np.uint8:
        raise ValueError("Four aligned reference frames required")
    ft = spectra(y)
    targets = np.stack([spectra(img) for img in refs], 1)
    # Canonical temporal order from first-to-last facial drift at training time.
    a, b = [cv2.GaussianBlur(x, (0, 0), 2.) for x in (refs[0], refs[-1])]
    match = cv2.matchTemplate(b[132:456, 80:432], a[180:408, 128:384], cv2.TM_CCOEFF_NORMED)
    dy, dx = np.unravel_index(match.argmax(), match.shape)
    if (int(dx)-48)+.35*(int(dy)-48) < 0:
        targets = targets[:, ::-1]
    power = np.abs(ft)**2
    scale = power.mean((1, 2), keepdims=True)+1.
    return (describe(ft), power/scale, targets*ft[:, None].conj()/scale[:, None],
            np.abs(targets)**2/scale[:, None])


def transport(y, model, neighbors=32):
    desc, power, cross, target = model
    if not 1 <= neighbors <= len(desc):
        raise ValueError("Insufficient training tiles")
    ft = spectra(y)
    query = describe(ft)
    spread = np.maximum(.35, desc.std(0))
    dist = np.mean(((query[:, None]-desc)/spread)**2, axis=2)
    ids = np.argsort(dist, axis=1)[:, :neighbors]
    gain = []
    for j, idx in enumerate(ids):
        weights = 1./(.1+dist[j, idx])
        weights = (weights/weights.sum())[:, None, None]
        def smooth(z):
            centered = np.roll(z, 32, axis=0)
            filtered = cv2.GaussianBlur(centered, (5, 5), 1., borderType=cv2.BORDER_REFLECT)
            return np.roll(filtered, -32, axis=0)
        a = smooth((power[idx]*weights).sum(0))
        c = (cross[idx]*weights[:, None]).sum(0)
        b = (target[idx]*weights[:, None]).sum(0)
        corr = np.stack([smooth(v.real)+1j*smooth(v.imag) for v in c])
        energy = np.stack([smooth(v) for v in b])
        floor = .0005+.000005*RADIUS**2
        # Shrink weak phase estimates to the observed phase, not zero.
        q = (corr+.25*a+floor)/(1.25*a+floor)
        amp = np.sqrt((energy+floor)/(a+floor))
        q *= np.clip(amp/(np.abs(q)+.05), 1., 3.)
        gain.append((q-1.)/np.maximum(1., np.abs(q-1.)/4.))
    correction = np.zeros((len(ft), 4, SIDE, SIDE//2+1), 'complex64')
    correction[:, :, ROWS, :33] = ft[:, None]*np.stack(gain)*GATE
    delta = np.fft.irfft2(correction, s=(SIDE, SIDE), axes=(-2, -1))
    total = np.zeros((4, 512, 512), 'f')
    norm = np.zeros((512, 512), 'f')
    for r, d in zip(TILES, delta):
        total[(slice(None), *r)] += d*WINDOW
        norm[r] += WINDOW**2
    return np.clip(total/np.maximum(norm, .25), -40., 40.)


def candidates(bank, model, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected six aligned BGR8 faces")
    clean = screen_route(bank[0])[0]
    delta = transport(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), model)
    pics = np.stack([*bank[:2], *[pixels(bank[1].astype('f')+d[..., None]) for d in delta]])
    meta = select(clean, pics, [float(detect(q)) for q in pics[2:]])
    return pics, meta


def decode_endpoints(bank, predict):
    """Decode both temporal extremes, retaining a second contour-guided pair."""
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected four ordered predictions and two source views")
    clean = screen_route(bank[0])[0]
    raw, guided = [], []
    for j, other in ((2, 5), (5, 2)):
        z = bank[j].astype('f')
        cue = z+np.clip(.85*(z-bank[other]), -16., 16.)
        feed = pixels(.70*cue+.30*clean)
        p = predict(feed)
        raw.append(p)
        # Reinsert local contour error at wavelengths above the fine texture.
        d = z-p.astype('f')
        low = cv2.GaussianBlur(d, (0, 0), 2.5)
        dc = cv2.GaussianBlur(d, (0, 0), 12.)
        guided.append(pixels(p.astype('f')+np.clip(.65*low-.45*dc, -28., 28.)))
    return np.stack([*bank[:2], *raw, *guided])


def shadows(image):
    """Compress deep shadows for decoding only; never replace the observation."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a BGR8 crop")
    x = image.astype('f')
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    roi = np.s_[195:405, 142:370]
    amount = float(np.clip((105.-np.median(y[roi]))/45., 0., 1.))
    if amount == 0.:
        return image.copy()
    # A global curve cannot paint in edges. Preserve the extrema and suppress
    # excess red in very dark captures without selecting individual face parts.
    chroma = x-y[..., None]
    red = float(np.median(chroma[roi][..., 2]))
    sat = 1.-amount*np.clip(red/45., 0., .85)
    lifted = 255.*np.log1p(14.*y/255.)/np.log(15.)
    return pixels((y+amount*(lifted-y))[..., None]+sat*chroma)
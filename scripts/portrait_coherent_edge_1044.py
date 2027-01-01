"""Estimate a nonnegative exposure and separate its two spatial lobes."""
import cv2
import numpy as np


def gray(x):
    if x.shape != (512, 512, 3) or x.dtype != np.uint8:
        raise ValueError('expected BGR8 face crop')
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def exposure(raw, prior):
    """Weighted least squares on windowed face structure with a simplex prior."""
    w = np.hanning(400).astype('f')
    def spectrum(x):
        t = gray(x)[72:472, 56:456]
        high = smooth(t, 1.)-smooth(t, 5.)
        return np.fft.rfft2(high*w[:, None]*w)
    a, b = spectrum(raw), spectrum(prior)
    power = abs(b)**2
    cross = a*b.conj()
    ridge = max(1., float(power.mean())*.8)
    yy, xx = np.mgrid[-32:33, -32:33]
    support = (xx*xx+yy*yy <= 32**2)
    def forward(k):
        return np.fft.rfft2(np.roll(np.pad(k, ((0,335),(0,335))),(-32,-32),(0,1)))
    def crop(z):
        return np.roll(np.fft.irfft2(z),(32,32),(0,1))[:65,:65]
    def projected(v):
        # Euclidean projection of supported coefficients onto the unit simplex.
        s = np.sort(v[support])[::-1]
        offset = ((np.cumsum(s, dtype=float)-1.)/np.arange(1,len(s)+1)).max()
        return (np.maximum(v-offset, 0.)*support).astype('f')
    if not power.any():
        return (xx*xx+yy*yy == 0).astype('f')
    k = projected(crop(cross/(power+ridge)))
    y = k
    for j in range(24):
        nxt = projected(y-crop((forward(y)*(power+ridge)-cross)/(power.max()+ridge)))
        y = nxt + j/(j+3.)*(nxt-k)
        k = nxt
    return k


def split(k):
    if (k.shape != (65,65) or not np.isfinite(k).all() or k.min() < 0
            or not np.isclose(k.sum(), 1., atol=1.e-5)):
        raise ValueError('invalid exposure')
    coords = np.indices(k.shape).reshape(2,-1).astype(float)
    coords -= (coords@k.ravel())[:,None]
    eig, basis = np.linalg.eigh((coords*k.ravel())@coords.T)
    distance = (basis[:,1]@coords).reshape(k.shape)
    gate = .5+.5*np.tanh(distance/max(1., np.sqrt(eig[1])*.3))
    return k*gate, k*(1.-gate)


def generate(raw, prior):
    k = exposure(raw, prior)
    def transfer(h):
        return np.fft.rfft2(np.roll(np.pad(h,((0,511),(0,511))),(-32,-32),(0,1)))
    def plane(pic):
        return np.pad(gray(pic), 32, mode='reflect')
    base = plane(prior)
    target = plane(raw)
    a, b = map(transfer, split(k))
    residual = np.fft.rfft2(target)-(a+b)*np.fft.rfft2(base)
    def correction(h, reg):
        return np.fft.irfft2(residual*h.conj()/(abs(h)**2+reg))[32:-32,32:-32].astype('f')
    joint = correction(a+b,.09)
    left, right = correction(a,.04), correction(b,.04)
    def draw(delta):
        # Restrict the update to supported face frequencies.
        low = smooth(delta, 12.)
        middle = smooth(delta, 1.35)-low
        fine = smooth(delta, .65)-smooth(delta, 1.35)
        level = np.sqrt(smooth(middle*middle, 6.)+1.)
        update = (middle+.6*fine)*np.minimum(1.,18./level)
        result = prior.astype('f')+.65*smooth(raw.astype('f')-prior, 12.)+update[...,None]
        return np.clip(np.rint(result),0,255).astype(np.uint8)
    # Opposite signed changes in the null space leave joint replay unchanged
    # before band limiting. Each endpoint is rendered separately.
    u = np.fft.rfft2(np.pad(left-right,32,mode='reflect'))
    def convolve(h):
        return np.fft.irfft2(h*u)[32:-32,32:-32].astype('f')
    return np.stack([prior, draw(joint), draw(left), draw(right),
                     draw(joint+convolve(b)), draw(joint-convolve(a))])


def capture_candidates(raw, decode):
    """Recondition two scales and apply a bounded exposure correction."""
    from portrait_contour_969 import screen_route
    from portrait_camera_979 import condition
    clean, _, strong = screen_route(raw)
    frames = []
    for side in (96, 56):
        x = cv2.resize(clean, (side, side), interpolation=cv2.INTER_AREA)
        x = cv2.resize(x, (512,512), interpolation=cv2.INTER_CUBIC)
        x = condition(x, strong)
        p = decode(x)
        q = generate(clean, p)[1]
        frames.extend([p, cv2.addWeighted(p,.66,q,.34,0.)])
    return np.stack(frames)


def neutral_candidates(raw, decode):
    """Reduce strong color casts before paired direct and mirrored decoding."""
    from portrait_contour_969 import screen_route
    clean = screen_route(raw)[0].astype('f')
    x = cv2.resize(clean, (80, 80), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(y[24:64,18:62], (5,95))
    gain = np.clip(145./max(hi-lo, 1.), .8, 1.45)
    mid = np.clip(128.-gain*(lo+hi)/2, -32., 48.)
    x = (gain*y+mid)[...,None]+.36*(x-y[...,None])
    x = cv2.resize(np.clip(np.rint(x),0,255).astype('uint8'), (512,512),
                   interpolation=cv2.INTER_CUBIC)
    return np.stack([decode(x), cv2.flip(decode(cv2.flip(x, 1)), 1)])


def relight(raw, pictures):
    """Return low-frequency color toward the capture before measuring diversity."""
    gray(raw)
    out = []
    for pic in pictures:
        gray(pic)
        delta = smooth(raw.astype('f')-pic, 18.)
        out.append(np.clip(np.rint(pic+.8*delta), 0, 255).astype(np.uint8))
    return np.stack(out)


def blend(prior, pictures):
    """Keep the single-image estimate's fine detail and borrow coarse structure."""
    gray(prior)
    images = []
    for x in pictures:
        gray(x)
        change = smooth(x.astype('f')-prior, 3.)
        delta = .55*change+.45*smooth(change, 13.)
        images.append(np.clip(np.rint(prior+delta),0,255).astype('uint8'))
    return np.stack(images)
"""Single-image JPEG coefficient constraints for optical portrait restoration."""
import cv2
import numpy as np
from scipy.fft import dctn, idctn

from portrait_radiometric_bank_1210 import kernel, replay, choose
from portrait_quantized_optics_1211 import constrain, reconstruct


def encode(pic, q):
    return cv2.imencode('.jpg', pic, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1]


def compress(pic, q):
    return cv2.imdecode(encode(pic, q), cv2.IMREAD_COLOR)


def estimate_quality(pic):
    """Locate an aligned JPEG grid by recompression stability, ignoring metadata."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected BGR8 crop')
    crop = pic[128:384, 128:384]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    def loss(q):
        candidate = cv2.cvtColor(compress(crop, q), cv2.COLOR_BGR2GRAY)
        return float(cv2.absdiff(candidate, gray).mean())
    return min(range(65, 98), key=loss)


def steps(q):
    """Read the encoder's luma table in raster order."""
    if not 1 <= q <= 100:
        raise ValueError('invalid quality')
    raw = encode(np.zeros((8, 8, 3), np.uint8), q).tobytes()
    offset = raw.index(b'\xff\xdb')+4
    if raw[offset] != 0:
        raise ValueError('expected an 8-bit luma table')
    y, x = np.indices((8, 8))
    zigzag = np.argsort(((x+y)*8 + np.where((x+y)%2, y, 7-y)).ravel())
    table = np.empty(64, 'f')
    table[zigzag] = np.frombuffer(raw, np.uint8, count=64, offset=offset+1)
    return table.reshape(8, 8)


def coeff(y):
    blocks = (y-128.).reshape(64, 8, 64, 8).transpose(0, 2, 1, 3)
    return dctn(blocks, axes=(-2, -1), norm='ortho')


def spatial(c):
    blocks = idctn(c, axes=(-2, -1), norm='ortho')
    return blocks.transpose(0, 2, 1, 3).reshape(512, 512)+128.


def project(y, center, width):
    return spatial(center+np.clip(coeff(y)-center, -width, width))


def refine(pic, base, meta, q):
    """Suppress inverse-filter grain and enforce luma intervals in observation space."""
    psf = kernel(*meta['fit'][:2])
    g = meta['gamma']
    table = steps(q)
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    center = np.rint(coeff(gray)/table)*table
    width = np.maximum(.2, .36*table)
    y = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype('f')
    # Suppress the noise floor more strongly under heavier quantization.
    noise = np.clip((100-q)*.8, 4., 14.)
    smooth = cv2.bilateralFilter(y, 7, float(noise*1.45), 2.)
    detail = smooth-cv2.GaussianBlur(smooth, (0, 0), 1.3)
    initial = base.astype('f')+(smooth-y+.22*detail)[..., None]
    linear = (initial.clip(0, 255)/255.)**g
    for _ in range(6):
        pred = 255*cv2.filter2D(linear, -1, psf).clip(0, 1)**(1./g)
        lum = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY)
        delta = project(lum, center, width)-lum
        target = (np.clip(pred+delta[..., None], 0, 255)/255.)**g
        linear = np.clip(linear+.88*cv2.filter2D(target-(pred/255.)**g, -1, psf), 0, 1)
    z = np.rint(255*linear**(1./g)).astype('u1')
    return constrain(pic, z, psf, g, rounds=4)


def score(pic, z, meta, q):
    _, rows = choose(pic, [(z, meta['gamma'])], meta['fit'])
    p = replay(z, kernel(*meta['fit'][:2]), meta['gamma'])
    diff = compress(p, q).astype('f')-pic
    return dict(rows[0], q=q, compressed=float(np.sqrt(np.mean(diff**2))),
                peak_compressed=float(np.max(np.abs(diff))))


def feedback(pic, z, meta, q, iterations=8):
    """Feed back only codec luminance differences beyond pixel rounding."""
    psf = kernel(*meta['fit'][:2])
    g = meta['gamma']
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    latent = z.astype('f')
    best = z
    cost = np.inf
    for i in range(iterations+1):
        draft = np.rint(latent).clip(0, 255).astype('u1')
        blurred = replay(draft, psf, g)
        encoded = compress(blurred, q)
        loss = np.mean((encoded.astype('f')-pic)**2)
        if loss < cost:
            best, cost = draft, loss
        if i == iterations:
            break
        diff = gray-cv2.cvtColor(encoded, cv2.COLOR_BGR2GRAY)
        # Use the optical adjoint and a smaller spatially localized innovation.
        update = cv2.filter2D(diff, -1, psf)
        latent += (1.2*update+.15*diff)[..., None]
    return constrain(pic, best, psf, g, rounds=4)


def grain(pic, z):
    """Estimate inverse-filter noise on low-contrast input tiles only."""
    obs = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype('f')
    energy = cv2.boxFilter((obs-cv2.GaussianBlur(obs, (0, 0), 2.))**2, -1, (15, 15))
    flat = energy <= np.quantile(energy, .35)
    return float(np.median(np.abs(y-cv2.GaussianBlur(y, (0, 0), 1.))[flat]))


def select(pic, base, candidate, meta, q):
    rows = [score(pic, x, meta, q) for x in (base, candidate)]
    # Never trade a passing optical replay for a failing one.
    for row, x in zip(rows, (base, candidate)):
        row['grain'] = grain(pic, x)
        row['cost'] = row['compressed'] + .25*row['grain']
    picked = min(range(2), key=lambda j: (not rows[j]['valid'], rows[j]['cost']))
    return (base, candidate)[picked], dict(rows[picked], picked=picked, alternatives=rows)


def recover(pic):
    base, meta = reconstruct(pic)
    if base is None or meta['block'] < .12:
        return base, meta
    q = estimate_quality(pic)
    candidate = feedback(pic, refine(pic, base, meta, q), meta, q)
    return finish(pic, base, candidate, meta, q)


def strengthen(pic, z, meta):
    """Boost existing coherent fine edges while leaving weak texture alone."""
    y = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype('f')
    low = cv2.GaussianBlur(y, (0, 0), 1.)
    dx, dy = [cv2.Sobel(low, -1, i, 1-i, scale=.125) for i in (1, 0)]
    def avg(a):
        return cv2.GaussianBlur(a, (0, 0), 2.)
    xx, yy, xy = avg(dx*dx), avg(dy*dy), avg(dx*dy)
    coherence = np.sqrt((xx-yy)**2 + 4*xy**2)/(xx+yy+12.)
    shift = .54*coherence*(y-low)
    sharpened = np.rint(z+shift[..., None]).clip(0, 255).astype('u1')
    return constrain(pic, sharpened, kernel(*meta['fit'][:2]), meta['gamma'], rounds=4)


def finish(pic, base, candidate, meta, q):
    z, record = select(pic, base, candidate, meta, q)
    if record['valid']:
        sharp = strengthen(pic, z, meta)
        check = score(pic, sharp, meta, q)
        if check['valid']:
            return sharp, dict(check, strengthened=True, fit=meta['fit'], selection=record)
    return z, dict(record, strengthened=False, fit=meta['fit'])
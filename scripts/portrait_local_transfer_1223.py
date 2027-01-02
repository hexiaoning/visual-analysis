"""Single-frame nonparametric camera-shake estimation in a portrait crop."""
import cv2
import numpy as np
from scipy.fft import rfft2, irfft2


def _otf(k, n):
    h  =  np.zeros((n, n), 'f')
    h[:len(k), :len(k)] = k
    return rfft2(np.roll(h, (-(len(k)//2),)*2, axis=(0, 1)))


def motion(pic):
    """Locate the negative real cepstrum peak in the inner face."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')[154:410, 128:384]
    w = np.outer(np.hanning(256), np.hanning(256))
    x, y0=np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256))
    a = np.log(1.+np.abs(np.fft.fft2((y-y.mean())*w))**2)
    freq = np.hypot(x, y0)
    v = np.fft.fftshift(np.fft.ifft2(a*np.exp(-(freq/.29)**4)).real)
    v = v[88:169, 88:169].copy()
    r = np.hypot(*np.mgrid[-40:41, -40:41])
    v[(r<7)|(r>39)]=0
    v[:40]=0
    if v.min() >= 0.:
        return 0, 0, 0.
    y, x = np.unravel_index(v.argmin(), v.shape)
    return int(x)-40, int(y)-40, float(-v[y, x])


def line(dx, dy):
    if not np.isfinite([dx, dy]).all() or np.hypot(dx, dy)>40:
        raise ValueError("invalid displacement")
    t = np.linspace(-.5, .5, 512)
    x, y = 32.+dx*t, 32.+dy*t
    a, b = x.astype(int), y.astype(int)
    k = np.zeros((65, 65), 'f')
    for j in range(2):
        for i in range(2):
            np.add.at(k, (b+j, a+i), (1-abs(x-a-i))*(1-abs(y-b-j)))
    return k/k.sum()


def estimate(pic, strength=1.):
    gray  =  cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')/255.
    dx, dy, _  =  motion(pic)
    n  =  512
    init  =  line(dx, dy)
    k  =  init.copy()
    rows, cols = np.indices((512, 512))
    win  =  np.exp(-.5*(((rows-285)/118.)**4+((cols-256)/138.)**4)).astype('f')
    g  =  np.stack([np.roll(gray, -1, axis=j)-gray for j in (0, 1)])*win
    target  =  rfft2(g)
    mask  =  cv2.dilate((init>0).astype('f'), np.ones((7, 7), 'f'))
    for t in range(6):
        h  =  _otf(k, n)
        den  =  abs(h)**2
        x  =  irfft2(np.conj(h)*target/(den+.008))
        for beta in (.006, .016, .05, .18):
            low  =  (x*x).sum(axis=0) < (strength*.000021/beta)
            x[:, low] = 0.
            x  =  irfft2((np.conj(h)*target+beta*rfft2(x))/(den+beta))
        pred  =  rfft2(x)
        p  =  (abs(pred)**2).sum(axis=0)
        prod  =  (pred.conj()*target).sum(axis=0)
        cut  =  np.quantile(p, .72)+1.e-6
        weight  =  1./(cut+p)
        for it in range(5):
            v  =  np.fft.fftshift(irfft2((prod-p*_otf(k, n))*weight))
            k  =  np.maximum(k+.9*v[224:289, 224:289], 0.)*mask
            k  =  .95*k+.05*init
        k  =  k/k.sum()
    return k


def denoise(pic, k, weight=.00048):
    n = 640
    h = _otf(k, n)
    s = np.arange(n)
    fade = np.clip(np.minimum(s, n-1-s)/56., 0, 1)
    fade = (fade[:, None]*fade[None, :]).astype('f')
    x = np.pad(pic.astype('f')/255., ((64, 64), (64, 64), (0, 0)), mode='reflect')
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    y = y*fade+.5*(1.-fade)
    f = rfft2(y)
    w = np.exp(2j*np.pi*s/n).astype('complex64')-1
    diff = np.stack(np.broadcast_arrays(w[:, None], w[None, :321]))
    grad = (abs(diff)**2).sum(0)
    z = f.copy()
    for beta in np.geomspace(.019, 1.2, 15):
        g = irfft2(diff*z)
        norm = (g*g).sum(0)
        shrink = 1./(1.+weight/float(beta)/(norm+.000001)**.72)
        high = (diff.conj()*rfft2(g*shrink)).sum(0)
        z = (f*h.conj()+float(beta)*high+.004*f)/(abs(h)**2+float(beta)*grad+.004)
    luma = irfft2(z)
    color = x-y[..., None]
    direct = irfft2(rfft2(color, axes=(0, 1))*(h.conj()/(abs(h)**2+.08*grad))[..., None], axes=(0, 1))
    result = luma[..., None]+.55*color+.45*direct
    return np.rint(result[64:-64, 64:-64]*255.).clip(0, 255).astype('u1')


def restore(pic):
    dx, dy, score  =  motion(pic)
    if score < .012 or consensus(pic)<7:
        return pic.copy(), (dx, dy, score)
    k  =  estimate(pic)
    z  =  denoise(pic, k)
    # Rapid intensity transitions along the motion are evidence against
    # deconvolution in that patch, especially in a stationary background.
    y  =  cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    a, b  =  [cv2.Sobel(y, -1, i, 1-i, scale=.125) for i in (1, 0)]
    along  =  abs(dx*a+dy*b)
    small  =  cv2.GaussianBlur(along, (0, 0), 1.2)
    smoothed  =  cv2.GaussianBlur((small>175.).astype('f'), (0, 0), 11.)
    yy, xx  =  np.indices(y.shape, dtype='f')
    prior  =  np.clip(2.-((xx-256.)/145.)**2-((yy-280.)/166.)**2, 0., 1.)
    gate  =  prior*np.exp(-smoothed*20.)
    result  =  pic+gate[..., None]*(z.astype('f')-pic)
    return np.rint(result).clip(0, 255).astype('u1'), (dx, dy, score)

def consensus(pic):
    """Vote across overlapping windows, allowing for sign ambiguity."""
    dx, dy, strength  =  motion(pic)
    if strength == 0.:
        return 0
    votes  =  0
    for j in (-55, 0, 55):
        for k in (-55, 0, 55):
            u, v, _  =  motion(np.roll(pic, (j, k), axis=(0, 1)))
            if min(np.hypot(dx-u, dy-v), np.hypot(dx+u, dy+v))<3.:
                votes += 1
    return votes


def score(raw, pic, k):
    y = cv2.cvtColor(pic, 6).astype('f')
    a = cv2.filter2D(y, -1, k[::-1, ::-1])
    b = cv2.cvtColor(raw, 6).astype('f')
    def norm(x):
        x = cv2.GaussianBlur(x, (0, 0), 1.25)-cv2.GaussianBlur(x, (0, 0), 5)
        return x/np.sqrt(9+cv2.GaussianBlur(x*x, (0, 0), 10))
    u, v = [norm(x)[175:415, 128:384] for x in (a, b)]
    return float(cv2.matchTemplate(u, v[6:-6, 6:-6], cv2.TM_CCORR_NORMED).max())


def rank(raw, pool, rep):
    from portrait_display_probes_1115 import select
    from portrait_mouth_guides_1222 import choose
    if len(pool)!=len(rep['rows']) or len(pool) not in (1, 2):
        raise ValueError("inconsistent pool")
    ids = choose(rep['rows'], rep['links'])
    if len(pool)==2:
        kernel = line(*motion(raw)[:2])
        matches = [score(raw, q, kernel) for q in pool]
        if (matches[1]>=matches[0]+.03 and 1 not in ids and
                select([rep['rows'][1]], []) and ids==[0]):
            ids = [1]
        return ids, matches
    return ids, []


def candidates(raw, decode, cal, detect, vectors):
    from portrait_carrier_1203 import evaluate
    z, params = restore(raw)
    pool = [decode(raw)]
    if not np.array_equal(raw, z):
        pool.append(decode(z))
    pool = np.stack(pool)
    rep = evaluate(raw, pool, cal, detect, vectors)
    ids, matches = rank(raw, pool, rep)
    return pool[ids], dict(rep, ids=ids, motion=params, replay=matches)
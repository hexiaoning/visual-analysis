"""Single-image motion kernel search with independent spatial replay."""
from functools import lru_cache

import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def kernel(length, angle):
    """Bilinear integration of a centered straight camera trajectory."""
    if not (0 <= length <= 32 and np.isfinite(angle)):
        raise ValueError("Invalid exposure")
    t = np.linspace(-.5, .5, 129)*length
    x, y = [17.+t*v for v in (np.cos(angle), np.sin(angle))]
    k = np.zeros((35, 35), 'f')
    for u in [np.floor(x), np.floor(x)+1]:
        for v in [np.floor(y), np.floor(y)+1]:
            np.add.at(k, (v.astype(int), u.astype(int)), (1-abs(u-x))*(1-abs(v-y)))
    return k/k.sum()


def transfer(k, side):
    buf = np.zeros((side, side), 'f')
    buf[:35, :35] = k
    return np.fft.rfft2(np.roll(buf, (-17, -17), axis=(0, 1))).real.astype('f')


@lru_cache(maxsize=1)
def templates():
    y, x = np.fft.fftfreq(128)[:, None], np.fft.rfftfreq(128)[None, :]
    radius = np.hypot(x, y)
    band = (radius > .04) & (radius < .31)
    directions = np.arctan2(y, x)[band]
    rings = np.rint(radius[band]*128).astype(int)
    # Remove radial falloff and the dominant oriented edge bias.
    nuis = np.column_stack([np.eye(41)[rings][:, 5:41],
                            np.cos(2*directions), np.sin(2*directions)])
    q, _ = np.linalg.qr(nuis)
    specs = [(length, degree) for length in (4, 6, 8, 10, 13, 16, 20, 25, 31)
             for degree in range(0, 180, 5)]
    a = np.stack([np.log(.012+transfer(kernel(l, np.deg2rad(d)), 128)[band]**2)
                  for l, d in specs])
    a -= (a@q)@q.T
    a /= np.maximum(1.e-6, np.linalg.norm(a, axis=1, keepdims=True))
    return specs, band, q.astype('f'), a


def rank(gray):
    specs, band, q, bank = templates()
    tiles = np.stack([gray[y:y+128, x:x+128] for y in (144, 208, 272, 336)
                      for x in (80, 144, 208, 272)])
    window = np.hanning(128).astype('f')
    tiles = (tiles-tiles.mean((1, 2), keepdims=True))*window[:, None]*window
    power = abs(np.fft.rfft2(tiles)[:, band])**2
    data = np.log(64.+np.median(power, axis=0)).astype('f')
    data -= q@(q.T@data)
    scores = bank@data/max(1.e-6, np.linalg.norm(data))
    keep = []
    for i in np.argsort(-scores, kind='stable'):
        l, d = specs[i]
        if all(abs(l-u) >= .35*max(l, u) or 15 <= abs(d-v) <= 165
               for u, v, _ in keep):
            keep.append((l, d, float(scores[i])))
        if len(keep) == 4:
            break
    return keep


def inverse(image, spec):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    k = kernel(spec[0], np.deg2rad(spec[1]))
    padded = cv2.copyMakeBorder(gray, 32, 32, 32, 32, cv2.BORDER_REFLECT_101)
    h = transfer(k, 576)
    freq = np.fft.rfft2(padded)
    r = np.fft.fftfreq(576)[:, None]**2+np.fft.rfftfreq(576)[None, :]**2
    gain = h/(h*h+.002+.09*r+.6*r*r)
    gain[0, 0] = 1.
    diff = np.fft.irfft2(freq*(gain-1.))[32:-32, 32:-32]
    pred = image+32.*np.tanh(diff[..., None]/32.)
    out = np.clip(np.rint(pred), 0, 255).astype(np.uint8)
    replay = cv2.filter2D(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_32F, k)
    rms = np.sqrt(np.mean((replay-gray)[160:424, 112:400]**2))
    return out, float(rms)


def candidates(image):
    center, _, rms = restore_midpoint(image)
    specs = rank(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f'))
    outputs, errors = zip(*(inverse(image, s) for s in specs))
    pics = np.stack([image, center, *outputs])
    f = measured_features(pics, np.ones((512, 512), 'f'))
    fit = f@f[0]
    sharp = [float(edge_strength(q)) for q in pics]
    ids = [1]
    distinct = distinct_views(pics, image)
    for j, (spec, err) in enumerate(zip(specs, errors), 2):
        if (spec[2] >= .12 and err <= max(2., rms*1.25) and fit[j] >= .55
                and .95*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, i) for i in ids)):
            ids.append(j)
    return pics, dict(ids=ids, specs=specs, errors=errors, rms=rms, fit=fit.tolist(), edge=sharp)


def adaptive_inverse(image, spec, noise):
    """Estimate recoverable power from the blurred frame and a noise floor."""
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be finite and nonnegative")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    padded = cv2.copyMakeBorder(gray, 32, 32, 32, 32, cv2.BORDER_REFLECT_101)
    freq = np.fft.rfft2(padded)
    h = transfer(kernel(spec[0], np.deg2rad(spec[1])), 576)
    window = np.hanning(512).astype('f')
    weight = window[:, None]*window
    power = abs(np.fft.rfft2((gray-gray.mean())*weight, (576, 576), axes=(0, 1)))**2
    power = cv2.GaussianBlur((power/(weight**2).sum()).astype('f'), (0, 0), 5.)
    signal = np.maximum(0., 1.-noise**2/np.maximum(1.e-6, power))
    gain = signal*h/(h*h+.02)
    gain[0, 0] = 1.
    restored = np.fft.irfft2(freq*gain)[32:-32, 32:-32]
    return np.rint(image+np.clip(restored-gray, -24, 24)[..., None]).clip(0, 255).astype('uint8')
"""Experimental single-input optical preview of an existing motion candidate."""
import numpy as np

import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
import portrait_shutter_recovery as recovery
from portrait_screen_hypotheses import blur, _bytes, _check


def estimate(raw, guide):
    """Fit an elliptical Gaussian on windowed facial mid-band measurements."""
    taper = np.hanning(256).astype('f')
    def spectrum(pic):
        x = shared.luminance(pic)
        y = (blur(x, 1.)-blur(x, 14.))[166:422, 128:384]
        return np.fft.rfft2(y*taper[:, None]*taper[None, :])

    a, b = spectrum(raw), spectrum(guide)
    yp, xp = np.indices(a.shape)
    yp = np.where(yp < 128, yp, yp-256)
    valid = (xp*xp+yp*yp <= 40**2) & (xp*xp+yp*yp >= 4**2)
    y, x = [v[valid].astype(np.float32)*(np.pi/128.) for v in (yp, xp)]
    weight = np.sqrt(x*x+y*y)
    cross = (a[valid]*b[valid].conj()).real*weight
    power = np.abs(b[valid])**2*weight
    def choices():
        for angle in range(0, 180, 15):
            co = np.cos(np.deg2rad(angle))
            si = np.sin(np.deg2rad(angle))
            u, v = (co*x+si*y)**2, (si*x-co*y)**2
            for major in (1., 2., 3., 4., 5., 6., 8., 10.):
                for minor in (1., 2., 3., 4., 5., 6.):
                    if minor > major or (angle and minor == major):
                        continue
                    h = np.exp(-.5*(u*major**2+v*minor**2))
                    yield float(np.sum(h*(power*h-2.*cross))), angle, major, minor
    return min(choices())[1:]


def response(shape, params):
    angle, major, minor = params
    co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    y = 2.*np.pi*np.fft.fftfreq(shape[0])[:, None]
    x = 2.*np.pi*np.fft.rfftfreq(shape[1])[None, :]
    return np.exp(-.5*((major*(co*x+si*y))**2+(minor*(co*y-si*x))**2))


def transfer(p, prior):
    _check(prior)
    registered = shared.register(p, prior).astype('f')
    src = p.astype('f')
    base = blur(src, 14.)
    y = shared.luminance(src-base)
    hi = registered-blur(registered, 14.)
    z = shared.luminance(hi)
    aa, bb = [blur(blur(v, 2.5)**2, 15.) for v in (y, z)]
    gain = np.clip(np.sqrt((aa+24.)/(bb+24.)), .60, 1.3)
    return _bytes(base+hi*gain[..., None])


def spectrum(image):
    padded = np.pad(image.astype('f'), ((48, 48), (48, 48), (0, 0)), mode='reflect')
    return np.fft.rfft2(padded, axes=(0, 1))


def pixels(coefficients):
    field = np.fft.irfft2(coefficients, s=(608, 608), axes=(0, 1))
    return _bytes(field[48:-48, 48:-48])


def propose(raw, center, prior):
    """Fit an optical response, correct the prior, and taper it within the face."""
    _check(raw)
    _check(center)
    guide = transfer(center, prior)
    params = estimate(raw, guide)
    h = response((608, 608), params)[..., None]
    prior_fft = spectrum(guide)
    sharp = pixels(prior_fft+(spectrum(raw)-prior_fft*h)*h/(.15+h*h))
    y, x = np.indices((512, 512), dtype='f')
    r = np.hypot((x-256)/144., (y-292)/144.)
    w = .65*np.clip((1.17-r)/.32, 0., 1.)
    pic = _bytes(center+(sharp.astype('f')-center)*w[..., None])
    # Reblur the actual quantized, spatially blended candidate.
    replay = pixels(spectrum(pic)*h)
    return pic, replay, params


def revise(raw, rows, index, prior):
    i, center, record = rows[index]
    pic, replay, params = propose(raw, center, prior)
    m = anchor.measurements(raw, {i: pic})[i]
    regions = shared.agreement(shared.band(raw, (2., 12.)), shared.band(replay, (2., 12.)))
    if not (min(regions.values()) >= .85 and m['mean'] >= .95 and m['min'] >= .80
            and m['mid'] >= .82 and m['correlation'] >= .90 and m['noise'] <= .55*m['pre_detail']
            and 1.05*record['pre_detail'] <= m['pre_detail'] <= min(1.65*record['pre_detail'], 7.5)):
        return rows
    if not all(detail.different(other, pic) and detail.different(pic, other)
               for j, other, _ in rows if j != i):
        return rows
    output = list(rows)
    output[index] = (i, pic, dict(m, condition='optical-preview', local_guide=center,
                                  optical_replay=replay, optical_regions=regions, optical_params=params))
    return output


def expand(raw, rows, path, devices, *, cpu=False):
    index = next((k for k, (i, _, m) in enumerate(rows)
                  if i == 2 and m.get('condition') == 'local-shutter'), None)
    if index is None:
        return rows, devices

    def run(device):
        infer, hw = recovery.runner(path, device)
        prior = infer(recovery.prepare(raw))
        return revise(raw, rows, index, prior), [devices, hw]

    if not cpu:
        try:
            return run('GPU')
        except RuntimeError:
            pass
    return run('CPU')

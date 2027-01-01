"""Color portrait candidates from aligned captures, with a bypass for raw evidence."""
import cv2
import numpy as np

from portrait_shared_observation_942 import observe, project


def _check(x):
    if x.shape != (512, 512, 3) or x.dtype != np.uint8:
        raise ValueError("Expected 512px BGR bytes")


def _byte(x):
    return np.rint(x).clip(0, 255).astype(np.uint8)


def prepare(x):
    """Attenuate narrow spectral peaks and correct dark exposure only for generation."""
    _check(x)
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
    region = y[176:416, 128:384]
    gain = np.clip(np.log(.47)/np.log(np.clip(region.mean()/255., .035, .94)), .5, 1.)
    # Reflect the boundaries so the spectrum has no artificial image-edge step.
    reflected = cv2.copyMakeBorder(y, 64, 64, 64, 64, cv2.BORDER_REFLECT)
    freq = np.fft.fft2(reflected)
    logamp = np.log1p(np.abs(freq)).astype('f')
    excess = logamp-cv2.GaussianBlur(logamp, (0, 0), 5.)
    axis = np.fft.fftfreq(len(reflected)).astype('f')
    radius = np.hypot(axis[:, None], axis)
    high = np.clip((radius-.075)/.065, 0., 1.)
    peak = np.clip((excess-1.05)*.75, 0., 1.)
    peak = cv2.dilate(peak, np.ones((3, 3), np.uint8))
    notch = high*peak
    clean = np.fft.ifft2(freq*(1.-.98*notch)).real[64:-64, 64:-64].astype('f')
    noise = float(np.std((clean-y)[176:416, 128:384]))
    amount = float(np.clip(noise/9., 0., 1.))
    smooth = cv2.GaussianBlur(clean, (0, 0), 1.3)
    luma = clean+amount*.65*(smooth-clean)
    band = luma-cv2.GaussianBlur(luma, (0, 0), 4.)
    luma += (1.-amount)*.75*band
    chroma = x.astype('f')-y[..., None]
    chroma = cv2.GaussianBlur(chroma, (0, 0), 2.)
    rgb = np.clip(luma[..., None]+chroma, 0., 255.)/255.
    return _byte(255.*rgb**gain), dict(exponent=float(gain), suppression=amount, removed=noise)


def replay(source, proposal, side=32, levels=32):
    """Match channel block quantizers. This does not model the full camera."""
    _check(source)
    _check(proposal)
    return cv2.merge([project(observe(x, side, levels), levels, p)
                      for x, p in zip(cv2.split(source), cv2.split(proposal))])


def generate(source, restore):
    """Pass the original through unchanged to one model invocation."""
    prepared, info = prepare(source)
    raw = restore(source)
    direct = restore(prepared)
    mirror = cv2.flip(restore(cv2.flip(prepared, 1)), 1)
    return np.stack([replay(source, q) for q in (raw, direct, mirror)]), info


def select(source, pics):
    """Report edge strength and measured contour agreement, never identity probability."""
    from portrait_branches import measured_features
    from portrait_guided_phase import edge_strength
    from portrait_retain_anchor import distinct_views

    _check(source)
    if pics.shape != (3, 512, 512, 3) or pics.dtype != np.uint8:
        raise ValueError("Expected three candidate images")
    sharp = np.array([edge_strength(p) for p in pics])
    # Reduce the effect of the display lattice on measured contours.
    x = [cv2.GaussianBlur(p, (0, 0), 3.) for p in [source, *pics]]
    z = measured_features(x, np.ones((512, 512), 'f'))
    fit = z[1:]@z[0]
    different = distinct_views(pics, source)
    keep = []
    for j in np.argsort(-fit*np.minimum(sharp, sharp.max()*.9), kind='stable').tolist():
        if sharp[j] < .8*sharp.max() or fit[j] < .45:
            continue
        if all(different(j, k) for k in keep):
            keep.append(j)
    return keep, sharp, fit


def display(image):
    """Shadow lift and local contrast for viewing only, outside camera replay."""
    _check(image)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    level = y[176:416, 128:384].mean()
    gamma = np.clip(np.log(.48)/np.log(np.clip(level/255., .02, .95)), .5, 1.)
    color = 255.*(image.astype('f')/255.)**float(gamma)
    base = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    local = cv2.createCLAHE(clipLimit=1.75, tileGridSize=(6, 6)).apply(_byte(base))
    return _byte(color+.42*(local-base)[..., None])


def retain(source, generated):
    """Restore measured contours and gate model texture by local edge agreement."""
    _check(source)
    _check(generated)
    prepared, info = prepare(source)
    a = source.astype('f')
    b = generated.astype('f')
    # Avoid carrying gamma correction into the photometric constraints.
    if info['exponent'] < 1.:
        prepared = 255.*(prepared.astype('f')/255.)**(1./info['exponent'])
    guide = a+info['suppression']*(prepared.astype('f')-a)

    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)

    def local(x):
        return cv2.boxFilter(x, -1, (31, 31))

    def signal(x):
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        return blur(y, 1.8)-blur(y, 6.)

    x, y = signal(guide), signal(b)
    agreement = local(x*y)/np.sqrt((local(x*x)+1.)*(local(y*y)+1.))
    gain = np.clip(agreement, 0., 1.)[..., None]
    detail = b-blur(b, 2.2)
    measured = guide-blur(guide, 2.2)
    result = guide+gain*(1.1*detail-.7*measured)
    return replay(source, _byte(result))

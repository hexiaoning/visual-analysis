"""Estimate modulated screen texture before decoding a single portrait."""
import cv2
import numpy as np

ROI = np.s_[156:412, 128:384]


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def byte(x):
    return np.rint(x).clip(0, 255).astype('u1')


def carriers(gray):
    """Locate narrow peaks above the local background in a tapered central crop."""
    y = gray[ROI]
    w = np.hanning(256)
    p = np.abs(np.fft.fftshift(np.fft.fft2((y-smooth(y, 3))*np.outer(w, w))))
    u, v = np.meshgrid(np.arange(256)-128, np.arange(256)-128)
    score = p/(smooth(p, 6.)+80.)
    score[(np.hypot(u, v)<32) | (v<0) | (p<6000)] = 0
    frequencies = []
    for _ in range(8):
        a, b = np.unravel_index(score.argmax(), score.shape)
        if score[a, b] < 6:
            break
        frequencies.append((int(b-128), int(a-128)))
        for sign in (-1, 1):
            score[np.hypot(u-sign*(b-128), v-sign*(a-128)) < 12] = 0
    return frequencies


def remove_grid(raw):
    """Fit spatially changing phase and amplitude by local quadrature demodulation."""
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError('expected 512 square BGR8')
    image = raw.astype('f')
    peaks = carriers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    y, x = np.indices(raw.shape[:2], dtype='f')
    for u, v in peaks:
        phase = (2*np.pi/256)*(u*x+v*y)
        cos, sin = np.cos(phase)[...,None], np.sin(phase)[...,None]
        scale = max(2.6, 155/np.hypot(u,v))
        high = image-smooth(image, 2.)
        a, b = smooth(high*cos, scale), smooth(high*sin, scale)
        image -= 1.9*(a*cos+b*sin)
    return image, peaks


def condition(raw):
    """Reduce narrow glare, correct strong channel imbalance and lift shadows."""
    image, peaks = remove_grid(raw)
    image = smooth(image, 1.25)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    med = np.median(image[ROI], axis=(0,1))
    dark = np.median(y[ROI]) < 85
    if dark:
        ratio = np.float32([.89, .96, 1.12]) * np.mean(med)/np.maximum(med, 10)
        image *= np.clip(ratio, .65, 1.5)
        lo, hi = np.percentile(y[ROI], [4, 97])
        image = 20+192*np.clip((image-lo)/max(hi-lo, 60.), 0, 1.35)**.67
    else:
        low = smooth(image, 13.)
        light = np.minimum(image[:,:,0], image[:,:,1])
        excess = light-smooth(light, 12.)
        mask = np.clip((light-180)/35, 0, 1)*np.clip((excess-15)/30, 0, 1)
        mix = smooth(mask, 2.5)[...,None]
        image += mix*(low-image)
        image += .65*(image-smooth(image, 4.))
    return byte(image), dict(peaks=peaks, dark=bool(dark))


def alternative(raw):
    """Build a second input under a soft reflection and red-cast hypothesis."""
    image, peaks = remove_grid(raw)
    image = smooth(image, 1.5)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    med = np.median(image[ROI], axis=(0,1))
    cast = med[2] > 1.55*max(15., med[1])
    if cast:
        # Preserve observed relative shading but reduce the weight of clipped red.
        y = .56*y+.44*image[:,:,2]
        floor, ceiling = np.percentile(y[ROI], [2, 98])
        level = 12+203*np.clip((y-floor)/max(ceiling-floor, 70.), 0, 1.18)**.76
        chroma = image-y[...,None]
        image = level[...,None]+.26*chroma
    else:
        field = smooth(y, 20.)
        # Softly limit isolated narrow positive excursions without filling an eye.
        bright = np.clip((y-182)/25, 0, 1)*np.clip((y-field-12)/20, 0, 1)
        excess = smooth(bright*(y-field), 2.5)
        image -= excess[...,None]
        image += .9*(image-smooth(image, 5.))
    return byte(image), dict(peaks=peaks, cast=bool(cast))


def tone(decoded, cast):
    """Dampen a complementary cast after shadow expansion, retaining luminance."""
    if not cast:
        return decoded.copy()
    x = decoded.astype('f')
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[...,None]
    detail = smooth(y[...,0], .9)-smooth(y[...,0], 3.)
    return byte(.35*x + .65*y*np.float32([.91, .99, 1.07]) + .35*detail[...,None])


def bank(raw, decode):
    """Three single-image interpretations. The decoder must accept aligned BGR8."""
    from portrait_camera_979 import condition as original
    clean, _ = condition(raw)
    soft, info = alternative(raw)
    return np.stack([decode(original(raw, False)), tone(decode(clean), info['cast']),
                     cv2.flip(decode(cv2.flip(soft, 1)), 1)])


def evaluate(raw, images, cal, detect, vectors):
    """Use degridded input for feature comparison only. Keep raw replay checks."""
    from portrait_display_probes_1115 import assess, select
    report = assess(raw, raw, images, cal, detect, vectors)
    clean, peaks = remove_grid(raw)
    if peaks:
        v = vectors(np.concatenate([images, byte(smooth(clean, 1.25))[None]]))
        for i, row in enumerate(report['rows']):
            row['input_feature'] = row['feature']
            row['feature'] = float(v[i]@v[-1])
        report['ids'] = select(report['rows'],report['links'])
    report['links'] = supported_links(raw, images, report['links'])
    report['ids'] = select(report['rows'], report['links'])
    return report


def supported_links(raw, images, links):
    """Do not count differences that disappear when a suspected reflection is hidden."""
    from portrait_shape_veto_1043 import filter_links
    if not links:
        return []
    y = smooth(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f'), 3.)
    bright = ((y > 205) & (y-smooth(y, 20.) > 25)).astype('f')
    mask = smooth(cv2.dilate(bright, np.ones((25,25), 'u1')), 5.)[...,None]
    common = smooth(raw.astype('f'), 6.)
    covered = [byte(pic*(1-mask)+common*mask) for pic in images]
    return filter_links(covered, links, .20)
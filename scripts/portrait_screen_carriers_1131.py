"""Estimate and remove local screen carriers before offline portrait synthesis."""
import cv2
import numpy as np

from portrait_display_probes_1115 import byte, gray, smooth


def carriers(image):
    """Find narrow peaks in a tapered spectrum, discounting broad scene power."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("expected one aligned BGR face")
    y = gray(image)[128:448, 96:416]
    win = np.outer(np.hanning(320), np.hanning(320))
    power = np.abs(np.fft.fftshift(np.fft.fft2((y-smooth(y, 3.))*win)))/win.sum()
    background = cv2.GaussianBlur(power, (0, 0), 5.)
    v, u = np.indices(power.shape)-160
    ok = (np.hypot(v, u) > 38) & (power > 4.*background+.18)
    chosen = []
    for _ in range(8):
        if not ok.any():
            break
        j, k = np.unravel_index(np.argmax(power*ok), power.shape)
        x, y = k-160, j-160
        chosen.append((x, y))
        ok &= (np.minimum(np.hypot(v-y, u-x), np.hypot(v+y, u+x)) > 11)
    return chosen


def demodulate(image):
    """Estimate local complex carrier envelopes and suppress only coherent energy."""
    peaks = carriers(image)
    v, u = np.indices(image.shape[:2], dtype='f')
    result = image.astype('f')
    for x, y in peaks:
        phase = (2.*np.pi/320.)*(x*u+y*v)
        c, s = np.cos(phase)[..., None], np.sin(phase)[..., None]
        hp = result-smooth(result, 3.)
        # Two envelope scales measure whether the oscillation extends beyond a single edge.
        a, b = smooth(hp*c, 4.), smooth(hp*s, 4.)
        ar, br = smooth(a, 4.), smooth(b, 4.)
        w = np.clip((a*ar+b*br)/(a*a+b*b+2.), 0., 1.)
        result -= 2.*w*(c*a+s*b)
    return byte(result), peaks


def condition(image):
    clean, peaks = demodulate(image)
    y = gray(clean)
    roi = np.s_[178:403, 130:382]
    # Estimate exposure after carrier removal. Preserve the locations of dark facial edges.
    q = np.percentile(y[roi], [10, 50, 90])
    mid = q[1]
    pixels = clean[roi][y[roi] >= mid]
    color = np.mean(pixels.astype('f'), axis=0)
    balance = np.clip((color.mean()+8.)/(color+8.), .48, 1.8)
    neutral = clean.astype('f')*(.15+.85*balance)
    base = smooth(neutral, 1.45)
    light = gray(base)
    low = smooth(light, 28.)
    # The strength of the residual can vary by orders of magnitude across the crop.
    residual = light-low
    scale = np.sqrt(smooth(residual**2, 18.)+64.)
    detail = 57.*np.tanh(residual/(scale*1.75))
    mean = np.median(low[roi])
    tone = 133.+65.*np.tanh((low-mean)/78.)+detail
    chroma = base-light[..., None]
    corrected = byte(tone[..., None]+.32*chroma)
    # Present the same measured structure to a second renderer at reduced bandwidth.
    small = cv2.resize(corrected, (96, 96), interpolation=cv2.INTER_AREA)
    reduced = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
    return clean, corrected, reduced, peaks


def baseline(image, peaks):
    # Suppress the dominant grid before the neutral rendering. Very faint
    # carriers need less attenuation than the strongly aliased cases.
    sigma = 1.25
    if len(peaks) > 1:
        radius = float(np.hypot(*peaks[0]))
        sigma = float(np.clip(.5*320./max(radius, 1.), 1.25, 2.1))
    return cv2.GaussianBlur(image, (0, 0), sigma)


def display(pic):
    """Lift heavy shadows and reduce color casts without transferring features."""
    y = gray(pic)
    zone = y[177:410, 131:381]
    median = np.median(zone)
    weight = float(np.clip((115.-median)/80., 0., 1.))
    if not weight:
        return pic.copy()
    mono = y[..., None]
    neutral = mono+.24*(pic-mono)
    lifted = 255.*np.power(np.clip(neutral/255., 0., 1.), .56)
    return byte(pic+weight*(lifted-pic))


def restore(image, generate, calibration, detect, vectors):
    """Both routes use the same offline generator. Qualify the displayed pixels."""
    from portrait_display_probes_1115 import assess
    from portrait_complement_1117 import select
    clean, corrected, _, peaks = condition(image)
    proposals = np.stack([display(generate(q)) for q in (baseline(image, peaks), corrected)])
    report = assess(image, clean, proposals, calibration, detect, vectors)
    report['ids'] = select(report)
    if not report['ids']:
        retry = np.stack([remove_lines(p) for p in proposals])
        if not np.array_equal(retry, proposals):
            proposals = retry
            report = assess(image, clean, proposals, calibration, detect, vectors)
            report['ids'] = select(report)
            report['retry'] = True
    return proposals, report


def remove_lines(pic):
    """Remove narrow high-frequency peaks within overlapping facial patches."""
    from portrait_display_probes_1115 import periodicity
    win = np.outer(np.hanning(64), np.hanning(64))
    freq = np.fft.fftfreq(64)
    band = np.hypot(freq[:, None], freq) > .18
    best = pic
    for _ in range(3):
        before = periodicity(best)
        if before <= .05:
            break
        y = gray(best)
        delta = np.zeros_like(y)
        for v in range(192, 321, 32):
            for u in range(128, 321, 32):
                patch = y[v:v+64, u:u+64]
                z = np.fft.fft2((patch-patch.mean())*win)
                power = abs(z)**2
                limit = .02*(power[band].sum()+1.e6)
                if power[band].max() < 2.*limit:
                    continue
                excess = np.maximum(0., 1.-np.sqrt(limit/(power+1.e-8)))
                delta[v:v+64, u:u+64] += 1.8*win*np.fft.ifft2(z*excess*band).real
        candidate = byte(best-delta[..., None])
        if periodicity(candidate) >= before and before > .14:
            candidate, _ = demodulate(best)
        if periodicity(candidate) >= before:
            break
        best = candidate
    return best
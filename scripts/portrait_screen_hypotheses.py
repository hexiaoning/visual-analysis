"""Offline research probes for aligned, photographed screens (512x512 BGR)."""
import cv2
import numpy as np


def _check(image):
    if not isinstance(image, np.ndarray) or image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned 512x512 uint8 BGR face")


def _bytes(image):
    return np.uint8(np.rint(np.clip(image, 0., 255.)))


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)


def geometry(gray, scale):
    guide = blur(gray, scale)
    def diff(a, x, y):
        return cv2.Sobel(a, -1, x, y, scale=.125)
    dx, dy = diff(guide, 1, 0), diff(guide, 0, 1)
    xx, xy, yy = [blur(a, scale*1.55) for a in (dx*dx, dx*dy, dy*dy)]
    power = xx + yy
    structure = np.sqrt((xx-yy)**2+4*xy**2)/(power+.5)
    length = np.sqrt(dx*dx+dy*dy+.16)
    nx, ny = dx/length, dy/length
    normal = diff(length, 1, 0)*nx + diff(length, 0, 1)*ny
    amplitude = scale*structure*np.tanh(-2.*scale*normal/(np.sqrt(power)+.6))
    return amplitude*nx, amplitude*ny, structure


def candidates(image):
    """Yield five internal scales from a single corrected crop, without a reference."""
    _check(image)
    signal = image.astype(np.float32)
    y = cv2.cvtColor(signal, cv2.COLOR_BGR2GRAY)
    yy, xx = np.indices(y.shape, dtype=np.float32)
    mask = np.clip((230-np.hypot(xx-256, yy-305))/48., 0., 1.)
    base = blur(y, .85)
    hx, hy, confidence = geometry(y, 1.6)
    moved = cv2.remap(base, xx+.8*hx, yy+.8*hy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    band = base-blur(base, 1.7*1.6)
    change = (moved-base)+(.18+.72*confidence)*band
    delta = mask*38.*np.tanh(change/38.)
    yield "transport", _bytes(signal+delta[:, :, None])

    mask = np.clip((234-np.hypot(xx-256, yy-302))/48., 0., 1.)
    centre, wide, haze = (blur(y, s) for s in (3.7, 10., 20.))
    hx, hy, confidence = geometry(blur(y, 1.45), 2.8)
    colour = blur(signal-y[:, :, None], 1.35)
    for name, width, gain, mix, move in (
        ("structure", 2.6, 1.75, 1.35, .16),
        ("gentle", 1.1, .40, .24, .035),
        ("broad", 3.6, .95, .91, .035),
        ("soft", 4.3, .65, .59, .035),
    ):
        filtered = blur(y, width)
        fine = filtered-blur(y, 2.6*width)
        moved = cv2.remap(filtered, xx+move*hx, yy+move*hy, cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT_101)
        detail = ((moved-filtered)+gain*fine*(.5+.5*confidence)
                  + mix*(centre-wide)+.35*mix*(wide-haze))
        target = filtered+mask*44.*np.tanh(detail/44.)
        yield name, _bytes(colour+target[:, :, None])


def expose(crop, side=48):
    """Condition a generator input only. The tone and colour prior can change appearance."""
    _check(crop)
    if side not in (48, 72):
        raise ValueError("Expected a 48 or 72 pixel condition")
    small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), .82)
    source = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    y = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    yy, xx = np.indices(y.shape)
    inside = ((xx-256)/122)**2+((yy-306)/113)**2 < 1
    lo, med, hi = np.percentile(y[inside], [6, 50, 94])
    center = np.median(source[inside], axis=0)
    base = blur(y, 17.)
    scale = np.clip(114./max(1., hi-lo), .45, 1.4)
    luminance = 143.+scale*((y-med)-.48*(base-med))
    tint = np.float32([119, 138, 163])+.64*(source-center-(y-med)[:, :, None])
    toned = tint+(luminance-139)[:, :, None]
    lift = .82
    z = _bytes(source*(1-lift)+lift*toned).astype(np.float32)
    y = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)
    yy, xx = np.indices(y.shape, dtype=np.float32)
    alpha = np.clip((183-np.hypot((xx-256)*1.12, yy-300))/45., 0., 1.)
    central = y[alpha == 1.]
    span = np.percentile(central, 95)-np.percentile(central, 5)
    weight = np.float32(min(1., 78./max(span, 1.)))
    target = weight*(.6*blur(y, 10.)+.4*y-np.median(central))+151.
    return _bytes(z+(target-y)[:, :, None]*alpha[:, :, None])


def replay(observed, candidate):
    """Fit blur by mid-band correlation. Scores measure image structure, not identity."""
    _check(observed)
    _check(candidate)
    yy, xx = np.indices(observed.shape[:2])
    mask = ((xx-256)/122)**2+((yy-306)/113)**2 < 1

    def gray(image):
        return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)

    def band(y):
        values = (blur(y, 2.)-blur(y, 12.))[mask].astype(np.float64)
        values -= values.mean()
        return values / max(1e-6, np.sqrt(np.sum(values**2)))

    src, guess = gray(observed), gray(candidate)
    anchor = band(src)
    # Prefer the least blur on ties. Do not warp landmarks to improve the fit.
    scores = [float(np.sum(anchor*band(blur(guess, s) if s else guess)))
              for s in range(11)]
    sigma = int(np.argmax(scores))
    image = candidate.astype(np.float32)
    if sigma:
        image = blur(image, sigma)
    a, b = image[mask], observed[mask].astype(np.float32)
    gain = np.clip(b.std(axis=0)/np.maximum(a.std(axis=0), 1.), .5, 2.)
    display = (image-a.mean(axis=0))*gain+b.mean(axis=0)
    detail = float(np.sqrt(np.mean((blur(guess, .65)-blur(guess, 2.2))[mask]**2)))
    return _bytes(display), dict(sigma=sigma, correlation=float(np.clip(scores[sigma], -1., 1.)),
                                 detail=detail)

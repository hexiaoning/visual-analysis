"""Remove recapture interference in sensor coordinates before face alignment."""
import cv2
import numpy as np

from portrait_carrier_1203 import byte, smooth, condition, alternative, tone


def suppress(pic):
    """Overlap-add analysis using local spectral outliers relative to radial medians."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected an unwarped 512px BGR8 crop')
    y, x = np.mgrid[-64:64, -64:64]
    radius = np.hypot(x, y)
    bins = np.minimum(15, (radius/5).astype(int))
    # Fit one shared suppression mask per tile to avoid introducing color fringes.
    win = np.outer(np.hanning(128), np.hanning(128)).astype('f')
    padded = np.pad(pic.astype('f'), ((64, 64), (64, 64), (0, 0)), mode='reflect')
    out = np.zeros_like(padded)
    mass = np.zeros(padded.shape[:2], 'f')
    indices = [np.flatnonzero(bins == i) for i in range(16)]
    for v in range(0, 513, 64):
        for u in range(0, 513, 64):
            part = np.s_[v:v+128, u:u+128]
            tile = padded[part]
            avg = tile.mean(axis=(0, 1))
            spectrum = np.fft.fft2((tile-avg)*win[..., None], axes=(0, 1))
            amplitude = np.fft.fftshift(np.linalg.norm(spectrum, axis=2))
            profile = np.array([np.median(amplitude.ravel()[ids]) for ids in indices])
            ratio = amplitude/(profile[bins]+80.)
            peaks = cv2.dilate(np.log1p(ratio), np.ones((3, 3), 'u1'))
            opacity = smooth(np.clip((peaks-1.65)/.9, 0., 1.), 1.1)
            gain = 1.-.998*opacity*np.clip((radius-11.)/6., 0., 1.)
            filtered = np.fft.ifft2(spectrum*np.fft.ifftshift(gain)[..., None], axes=(0, 1)).real
            out[part] += (filtered + avg*win[..., None])*win[..., None]
            mass[part] += win*win
    return byte(out[64:-64, 64:-64]/mass[64:-64, 64:-64, None])


def prepare(pic, matrix):
    """Correct fine screen texture before resampling, then recover broad facial edges."""
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('expected an affine alignment')
    cleaned = suppress(pic)
    aligned = cv2.warpAffine(cleaned, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT_101)
    normal, info = condition(aligned)
    soft, opts = alternative(aligned)
    base = soft if opts['cast'] else normal
    y = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype('f')
    small = smooth(y, 1.7)
    broad = smooth(y, 4.8)
    weight = np.clip((np.std(y[164:412, 128:384])-23.)/38., 0., 1.)
    shift = (1.25-.8*weight)*np.clip(small-broad, -24., 24.)
    return byte(base.astype('f')+shift[..., None]), opts['cast']


def generate(pic, matrix, decode):
    view, cast = prepare(pic, matrix)
    return tone(decode(view), cast)


def reflected_branch(pic, matrix):
    """An optional illumination hypothesis, always evaluated against the unmodified input."""
    clean = suppress(pic)
    x = cv2.warpAffine(clean, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT_101)
    low = smooth(x.astype('f'), 1.5)
    y = low.min(-1)
    v, u = np.indices(y.shape)
    # Isolated, nearly white islands on the periphery of the eye band.
    region = (v > 180) & (v < 267) & (abs(u-256) > 78) & (abs(u-256) < 148)
    bright = (y > 190) & (y-smooth(y, 16.) > 19.)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype('u1'))
    mask = np.zeros(y.shape, 'u1')
    for i in range(1, count):
        _, _, w, h, area = stats[i]
        if 45 <= area <= 720 and max(w, h) <= 42 and np.mean(region[labels == i]) > .8:
            mask[labels == i] = 1
    soft, opts = alternative(x)
    if opts['cast']:
        # Compress bright strokes in very dark hair, retaining broad shading.
        gray = cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY).astype('f')
        field = smooth(gray, 12.)
        upper = np.clip((210.-v)/32., 0., 1.)*np.clip((80.-field)/40., 0., 1.)
        gray -= upper*np.maximum(gray-field, 0.)
        median = np.median(gray[174:406, 144:368])
        gray = 128 + 106*np.tanh((gray-median)/118.)
        view = byte(gray[..., None]*np.float32([.91, 1., 1.09]))
    else:
        view, _ = condition(x)
    if mask.any():
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        fill = cv2.inpaint(view, mask, 6., cv2.INPAINT_TELEA)
        alpha = smooth(mask.astype('f'), 2.)[..., None]
        view = byte(view+(fill.astype('f')-view)*alpha)
    return view, mask, opts['cast']


def low_frequency_branch(pic, matrix):
    """Test smooth continuation of local illumination around a peripheral highlight."""
    view, mask, cast = reflected_branch(pic, matrix)
    if not mask.any():
        return view, mask, cast
    view, _ = condition(cv2.warpAffine(suppress(pic), matrix, (512, 512),
                                       flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
    # Extend farther away from the face, not into the pupil.
    _, u = np.indices(mask.shape)
    outer = (abs(u-256) > 83).astype('f')
    extended = cv2.dilate(mask, np.ones((29, 61), 'u1'))*outer
    weights = 1.-extended
    field = smooth(view.astype('f')*weights[..., None], 15.)/np.maximum(
        .02, smooth(weights, 15.)[..., None])
    alpha = smooth(extended, 4.)[..., None]
    return byte(view*(1.-alpha)+field*alpha), mask, False


def screen_artifacts(z, mask, cast):
    """Return suspected bright stroke counts, not a statement about their origin."""
    gray = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype('f')
    residual = gray-smooth(gray, 8.)
    dark = smooth(gray, 15.) < 70.
    strokes = np.count_nonzero(((residual > 26.) & dark)[128:192, 140:375]) if cast else 0
    glow = np.count_nonzero((residual > 18.) & (gray > 184.) & (mask > 0))
    return int(strokes), int(glow)


def select_screen(report, pool, mask, cast):
    """Only suppress an artifact if a passing alternative actually reduces it."""
    from portrait_display_probes_1115 import select
    rows = report['rows']
    if len(rows) != len(pool) or mask.shape != (512, 512):
        raise ValueError('invalid artifact screening data')
    scores = [screen_artifacts(x, mask, cast) for x in pool]
    good = [i for i, row in enumerate(rows) if select([row], [])]
    suppressed = set()
    for k, limit in enumerate((300, 70)):
        if any(scores[i][k] < limit//4 for i in good):
            suppressed.update(i for i in good if scores[i][k] > limit)
    clean = [dict(row, clear=False) if i in suppressed else row for i, row in enumerate(rows)]
    return select(clean, report['links']), scores


def propose(pic, matrix, decode, calibration, detect, vectors):
    """Generate and screen a native sensor crop. The caller supplies offline models."""
    from portrait_carrier_1203 import evaluate
    raw = cv2.warpAffine(pic, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
    cast = alternative(raw)[1]['cast']
    base = tone(decode(condition(raw)[0]), cast)
    new = generate(pic, matrix, decode)
    view, mask, alt_cast = low_frequency_branch(pic, matrix)
    alt = tone(decode(view), alt_cast)
    if mask.any():
        alt = limit_glare(base, alt, mask)
    pool = np.stack([base, new, alt])
    report = evaluate(raw, pool, calibration, detect, vectors)
    ids, scores = select_screen(report, pool, mask, cast)
    return pool[ids], dict(ids=ids, scores=scores, report=report)


def limit_glare(base, alternative_view, mask):
    """Restrict replacement to detected highlights and their immediate boundary."""
    if mask.shape != (512, 512) or mask.dtype != np.uint8 or mask.max() > 1:
        raise ValueError('expected a binary glare mask')
    local = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = cv2.GaussianBlur(local.astype('f'), (15, 15), 2.4)[..., None]
    return byte(base+(alternative_view.astype('f')-base)*alpha)
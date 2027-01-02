"""Select a clear representative among supported single-image projections."""
import numpy as np

from portrait_complement_1117 import select
from portrait_sensor_consistency_1133 import (byte, gray, smooth, demodulate,
                                               recover, learned, transfer)


def supported(image, prior, weights):
    views, meta = transfer(image, prior, weights)
    n = meta['size']
    if n is None or n < 64:
        return views, meta
    samples = recover(demodulate(image)[0], n)[0]
    q = learned(samples, weights)
    p = gray(prior)
    # Remove part of the generator texture only where measured edges
    # provide a replacement. Bound the gain in flat areas and near glare.
    fine = p-smooth(p, 1.)
    detail = q-smooth(q, 1.)
    amplitude = np.sqrt(smooth(detail*detail, 5.))
    confidence = amplitude/(amplitude+.65)
    residual = q-p
    structure = smooth(residual, 1.)-smooth(residual, 24.)
    delta = .8*structure+confidence*(2.4*detail-.85*fine)
    extra = byte(prior.astype('f')+delta[..., None])
    return np.concatenate([views, extra[None]]), meta


def representative(report):
    """Keep the diversity gate, break near-ties on clarity for a single group."""
    ids = select(report)
    if len(ids) != 1 or report['links'] or (report['meta']['size'] or 0) < 64:
        return ids
    rows = report['rows']
    valid = [j for j, row in enumerate(rows) if select(dict(rows=[row], links=[]))]
    def evidence(row):
        return .4*row['match']+.3*row['feature']+.2*np.mean(row['inner'])
    scores = {j: evidence(rows[j]) for j in valid}
    best = max(scores.values())
    close = [j for j in valid if scores[j] >= best-.008]
    return [max(close, key=lambda j: (rows[j]['clarity'], scores[j]))]


def exposure_pairs(image):
    from portrait_screen_carriers_1131 import condition, baseline
    _, corrected, reduced, peaks = condition(image)
    base = baseline(image, peaks)
    for src in (base, corrected, reduced):
        y = gray(src)
        low = smooth(y, 18.)
        contrast = y-low
        rms = np.sqrt(smooth(contrast**2, 12.)+16.)
        # Treat narrow bright bands as potential glare in one interpretation.
        band = y-smooth(y, 4.)
        robust = rms*np.tanh(band/rms)
        alternate = byte(src.astype('f')+(.7*robust-.6*np.maximum(0., band-rms)
                                          +.35*contrast)[..., None])
        yield src, alternate


def alternatives(image, generate, calibration, detect, vectors):
    """Render competing contrast interpretations from the same observation."""
    from portrait_screen_carriers_1131 import condition, display, remove_lines
    from portrait_display_probes_1115 import assess
    clean = condition(image)[0]
    views = []
    for src, alternate in exposure_pairs(image):
        for j, q in enumerate((src, alternate)):
            aligned = np.ascontiguousarray(q[:, ::-1]) if j else q
            result = generate(aligned)
            if j:
                result = np.ascontiguousarray(result[:, ::-1])
            views.append(remove_lines(display(result)))
    bank = np.stack(views)
    report = assess(image, clean, bank, calibration, detect, vectors)
    report['ids'] = select(report)
    return bank, report


def chromatic_views(image):
    """Estimate achromatic overlay suppression from the dominant channel."""
    clean, _ = demodulate(image)
    zone = clean[190:390, 125:385]
    med = np.median(zone, axis=(0, 1))
    channel = int(med.argmax())
    if med[channel] < 1.45*(np.median(med)+4.) or np.median(med) > 75.:
        return []
    a = smooth(clean.astype('f'), 1.9)
    dominant = a[..., channel]
    neutral = (a.sum(2)-dominant)*.5
    outputs = []
    for fraction in (.35, .8):
        u = np.maximum(dominant-fraction*neutral, 0.)
        high = max(float(np.percentile(u[190:390, 125:385], 95)), 32.)
        mono = 222.*np.power(u/high, .72)
        for width in (1., 3.4):
            y = smooth(mono, width)
            outputs.append(byte(np.repeat(y[..., None], 3, axis=2)))
    return outputs


def moderated(image):
    """Retain midtone color while attenuating a neutral overlay."""
    mono = chromatic_views(image)
    if not mono:
        return []
    clean, _ = demodulate(image)
    src = smooth(clean.astype('f'), 2.)
    chroma = src-gray(src)[..., None]
    result = []
    for pic in mono[1::2]:
        y = gray(pic)
        for strength in (.35, .65):
            lifted = 255.*(y/255.)**.65
            # Keep the background from collapsing to black.
            result.append(byte(.75*lifted[..., None]+.25*src+strength*chroma))
    return result


def infer(image, weights, generate, calibration, detect, vectors):
    """Route one aligned crop without inspecting any paired reference."""
    from portrait_screen_carriers_1131 import condition, baseline, display, remove_lines
    from portrait_display_probes_1115 import assess
    from portrait_sensor_consistency_1133 import grid
    clean, _, _, peaks = condition(image)
    if grid(clean)[0] is not None:
        prior = display(generate(baseline(image, peaks)))
        bank, meta = supported(image, prior, weights)
        report = assess(image, clean, bank, calibration, detect, vectors)
        report['meta'] = meta
        report['ids'] = representative(report)
    else:
        bank, report = alternatives(image, generate, calibration, detect, vectors)
        extra = chromatic_views(image)+moderated(image)
        if extra:
            tail = [remove_lines(display(generate(src))) for src in extra]
            bank = np.concatenate([bank, np.stack(tail)])
            report = assess(image, clean, bank, calibration, detect, vectors)
            report['ids'] = select(report)
    return [bank[j] for j in report['ids']], report
"""Detect periodic interference over several parts of the same exposure."""
import cv2
import numpy as np
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_shared_appearance import luminance

SIDE = 128
STEP = SIDE//2


def tiles():
    for y in range(0, 512+STEP, STEP):
        for x in range(0, 512+STEP, STEP):
            yield np.s_[y:y+SIDE, x:x+SIDE]


def periodic_mask(plane, window):
    """A single isolated edge should not determine the grid frequencies."""
    size = SIDE
    records = []
    for sl in tiles():
        spectrum = np.abs(np.fft.fft2(plane[sl]*window))
        # Use local spectral contrast instead of global magnitude, keeping
        # broad edges whose energy is spread across many orientation bins.
        log = np.log1p(spectrum).astype(np.float32)
        baseline = cv2.medianBlur(np.pad(log, 2, mode='wrap'), 5)[2:-2, 2:-2]
        records.append(log-baseline)
    field = np.stack(records).reshape(9, 9, size, size)[1:-1, 1:-1]
    excess = np.median(field, axis=(0, 1))
    f = np.fft.fftfreq(size)
    radius = np.hypot(f[:, None], f[None, :])
    peaks = np.clip((excess-.57)/.94, 0., 1.)*(radius > .085)
    grown = cv2.dilate(np.pad(peaks, 2, mode='wrap'), np.ones((3, 3), np.uint8))[2:-2, 2:-2]
    mask = blur(np.pad(grown, 5, mode='wrap'), .82)[5:-5, 5:-5]
    return np.maximum(peaks, mask)*np.clip((radius-.075)/.05, 0., 1.)


def filter_grid(raw):
    """Remove widely repeated Fourier peaks with overlap-add reconstruction."""
    _check(raw)
    pad = np.pad(raw.astype(np.float32), ((STEP, STEP), (STEP, STEP), (0, 0)), mode='reflect')
    taper = np.sin(np.pi*(np.arange(SIDE, dtype=np.float32)+.5)/SIDE)
    window = taper[:, None]*taper[None, :]
    light = luminance(pad)
    signal = light-blur(light, 1.6)
    mask = periodic_mask(signal, window)
    removed = np.zeros_like(pad)
    residual = pad-blur(pad, 2.)
    for sl in tiles():
        tile = residual[sl]*window[..., None]
        ft = np.fft.fft2(tile, axes=(0, 1))
        back = np.fft.ifft2(ft*mask[..., None], axes=(0, 1)).real
        removed[sl] += back*window[..., None]
    return _bytes((pad-removed)[STEP:-STEP, STEP:-STEP])


def prepare(clean):
    _check(clean)
    # Winsorize compact highlights that stand above their larger surroundings.
    base = blur(clean.astype(np.float32), 1.65)
    gray = luminance(base)
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43)))
    residual = gray-opened
    spikes = np.clip((residual-24.)/28., 0., 1.)
    cover = blur(cv2.dilate(spikes, np.ones((11, 11), np.uint8)), 3.)
    muted = gray-cover*np.maximum(0., residual-9.)
    # Compress extremes in shadows and highlights.
    shade = blur(muted, 23.)
    y = np.median(muted[206:389, 162:350])
    gain = np.clip(130./max(y,1.), .86, 2.4)
    u = (muted-shade)*np.sqrt(gain)+.52*(shade-y)+135.
    return _bytes(u[..., None]+.36*(base-gray[..., None]))


def proposal(raw, encode, decode):
    from portrait_full_anchor import anchor
    from portrait_generator_shapes import grid

    clean = filter_grid(raw)
    neutral = grid((), (0., 0., 0.))
    prior = decode((*encode(prepare(clean)), neutral))
    return anchor(clean, prior)


def supplement(raw, encode, decode, rows):
    """Append only a distinct full-face interpretation, never edit the primary."""
    from portrait_full_anchor import measurements, eligible
    from portrait_shutter_path import grid_energy
    from portrait_shutter_detail import different

    _check(raw)
    if not rows or len(rows) >= 4 or any(j == 29 for j, _, _ in rows):
        return rows
    if grid_energy(raw) < .01:
        return rows
    light = luminance(raw)[128:448, 96:416]
    if np.std(light-blur(light, 1.2)) < .45:
        return rows
    pic = proposal(raw, encode, decode)
    # Score against the unmodified observation, including clipped highlights.
    m = measurements(raw, {29: pic})[29]
    median = float(np.median([r['pre_detail'] for _, _, r in rows]))
    if (not eligible(29, m, median) or m['pre_detail'] < .80*median
            or m['noise'] > .56*m['pre_detail'] or m['mid'] < .80):
        return rows
    if not all(different(old, pic) for _, old, _ in rows):
        return rows
    return [*rows, (29, pic, dict(m, condition='grid-highlight'))]

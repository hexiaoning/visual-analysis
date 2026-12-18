"""Reconstruct only observable within-cell gradients of conditional texture changes."""
import cv2
import numpy as np

import portrait_texture_transport as texture

LABELS = texture.LABELS
ROI = texture.ROI
PatchPrior = texture.PatchPrior
select = texture.select


def gradient_lift(field, scale=7.):
    """Screened Poisson solve on a Neumann grid without crossing DC jumps."""
    if (not isinstance(field, np.ndarray) or field.ndim != 2
            or min(field.shape) < 16 or any(n % 16 for n in field.shape)
            or not np.isfinite(field).all() or not .5 <= scale <= 64):
        raise ValueError('Expected a finite plane of complete 16px cells')
    signal = field.astype('f')
    rhs = np.zeros_like(signal)
    for x, out in ((signal, rhs), (signal.T, rhs.T)):
        grad = np.diff(x, axis=1)
        # Edge u=15 -> 16 contains an arbitrary difference of block means.
        # Extrapolate only from gradients inside each adjacent observed cell.
        grad[:, 15::16] = .5*(grad[:, 14:-1:16]+grad[:, 16::16])
        out[:, :-1] -= grad
        out[:, 1:] += grad
    def spectrum(n):
        return np.float32(4*np.sin(np.arange(n)*np.pi/(2*n))**2)
    eigen = spectrum(len(rhs))[:, None]+spectrum(rhs.shape[1])[None, :]
    return cv2.idct(cv2.dct(rhs)/(eigen+scale**-2))


def _balance(base, shifted):
    # Preserve sub-3px structure even where the conditional center is smooth.
    def band(x):
        return x-cv2.GaussianBlur(x, (0, 0), 2.1)
    def rms(x):
        return np.sqrt(cv2.GaussianBlur(x*x, (0, 0), 8.)+2.25)
    fine = band(base)
    updated = band(shifted)
    gain = np.clip(rms(fine)/rms(updated), .78, 1.6)
    return shifted+.85*(gain-1.)*updated


def variants(raw, parents, prior, ridge):
    center, common, opened, lateral, sample = texture.fields(raw, parents, prior, ridge)
    y, x = np.indices(center.shape, dtype='f')
    w = np.clip(np.minimum.reduce([y, x, 287-y, 255-x])/24., 0., 1.)
    w = w*w*(3.-2.*w)

    def transfer(j, target, fraction):
        pic = parents[j].copy()
        base = texture._gray(pic[ROI])
        h = gradient_lift(target-base)
        low = cv2.GaussianBlur(h, (0, 0), 1.8)
        # Retain the decoder's finest structures to avoid erasing lashes
        # and inventing isolated dots when drawing a broad alternative.
        shifted = base+fraction*(.36*h+.64*low)
        correction = _balance(base, shifted)-base
        delta = w*55.*np.tanh(correction/55.)
        pic[ROI] = np.rint(pic[ROI].astype('f')+delta[..., None]).clip(0, 255)
        return texture.project_face(raw, parents[0], pic)

    yield transfer(0, center, .56)
    yield transfer(0, center+common, .56)
    for a, b, offset in ((1, 2, opened), (3, 4, lateral), (0, 0, sample)):
        yield transfer(a, center+.45*common+offset, .52)
        yield transfer(b, center+.45*common-offset, .52)


def predict(raw, bank, upsample, decode, prior, ridge, infer, *, high_recall=False):
    parents = list(texture.aperture.predict(raw, bank, upsample, decode))
    pics = parents+list(variants(raw, parents, prior, ridge))
    result = select(pics, infer)
    return [(LABELS[i], pics[i]) for i in result['expanded' if high_recall else 'ids']]
